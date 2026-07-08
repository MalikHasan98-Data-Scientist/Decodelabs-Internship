# Project 1: Advanced EDA & Feature Engineering

import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Importing plotting libraries
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
print("Loading dataset...")
df = pd.read_csv('Dataset for Data Analytics - Sheet1.csv')

# Keep a copy of original data
df_original = df.copy()

print(f"Dataset shape: {df.shape}")
print("\n" + "="*60)

# ============================================
# STEP 1: INITIAL DATA EXPLORATION
# ============================================
print("\nSTEP 1: Initial Data Exploration")
print("="*60)

# Basic info
print("\n1.1 Dataset Info:")
print(df.info())

print("\n1.2 First 5 rows:")
print(df.head())

print("\n1.3 Statistical Summary:")
print(df.describe())

# Check for missing values
print("\n1.4 Missing Values:")
missing_values = df.isnull().sum()
missing_percentage = (df.isnull().sum() / len(df)) * 100
missing_df = pd.DataFrame({'Missing Count': missing_values, 
                           'Percentage': missing_percentage})
print(missing_df[missing_df['Missing Count'] > 0])

# ============================================
# STEP 2: DATA CLEANING
# ============================================
print("\n\nSTEP 2: Data Cleaning")
print("="*60)

# Convert Date column to datetime
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

# Clean numeric columns - convert to numeric, coercing errors
numeric_cols = ['Quantity', 'UnitPrice', 'ItemsInCart', 'TotalPrice']
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

print(f"\n2.1 Converted Date column to datetime format")
print(f"2.2 Cleaned numeric columns: {numeric_cols}")

# Check missing values after conversion
print("\n2.3 Missing values after cleaning:")
print(df.isnull().sum())

# ============================================
# STEP 3: HANDLING MISSING VALUES
# ============================================
print("\n\nSTEP 3: Handling Missing Values")
print("="*60)

# Create a copy for imputation
df_imputed = df.copy()

# 3.1 Mean Imputation for UnitPrice
print("\n3.1 Applying Mean Imputation for UnitPrice...")
mean_imputer = SimpleImputer(strategy='mean')
df_imputed['UnitPrice_mean'] = mean_imputer.fit_transform(df_imputed[['UnitPrice']])
print(f"    Mean value used: {df_imputed['UnitPrice'].mean():.2f}")

# 3.2 Median Imputation for Quantity
print("\n3.2 Applying Median Imputation for Quantity...")
median_imputer = SimpleImputer(strategy='median')
df_imputed['Quantity_median'] = median_imputer.fit_transform(df_imputed[['Quantity']])
print(f"    Median value used: {df_imputed['Quantity'].median():.2f}")

# 3.3 KNN Imputation for TotalPrice
print("\n3.3 Applying KNN Imputation for TotalPrice...")
# Select numeric columns for KNN
knn_cols = ['Quantity', 'UnitPrice', 'ItemsInCart']
knn_imputer = KNNImputer(n_neighbors=5)
df_imputed[knn_cols + ['TotalPrice_knn']] = knn_imputer.fit_transform(df_imputed[knn_cols + ['TotalPrice']])
print("    KNN Imputation completed with 5 neighbors")

# Fill remaining missing values with median as fallback
for col in numeric_cols:
    if df_imputed[col].isnull().sum() > 0:
        median_val = df_imputed[col].median()
        df_imputed[col].fillna(median_val, inplace=True)
        print(f"    Filled remaining missing {col} with median: {median_val:.2f}")

print("\n3.4 Missing values after imputation:")
print(df_imputed.isnull().sum())

# ============================================
# STEP 4: OUTLIER DETECTION AND TREATMENT
# ============================================
print("\n\nSTEP 4: Outlier Detection and Treatment")
print("="*60)

df_outlier = df_imputed.copy()

# 4.1 Z-Score Method
print("\n4.1 Detecting outliers using Z-Score method (threshold=3)...")
z_score_cols = ['Quantity', 'UnitPrice', 'TotalPrice']

for col in z_score_cols:
    z_scores = np.abs(stats.zscore(df_outlier[col].dropna()))
    outliers_z = np.where(z_scores > 3)[0]
    print(f"    {col}: {len(outliers_z)} outliers detected")
    
    # Cap outliers at 3 standard deviations
    mean_val = df_outlier[col].mean()
    std_val = df_outlier[col].std()
    df_outlier[f'{col}_zscore'] = df_outlier[col].clip(
        lower=mean_val - 3*std_val, 
        upper=mean_val + 3*std_val
    )

# 4.2 IQR Method
print("\n4.2 Detecting outliers using IQR method...")
iqr_cols = ['Quantity', 'UnitPrice', 'TotalPrice', 'ItemsInCart']

for col in iqr_cols:
    Q1 = df_outlier[col].quantile(0.25)
    Q3 = df_outlier[col].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers_iqr = df_outlier[(df_outlier[col] < lower_bound) | 
                               (df_outlier[col] > upper_bound)]
    
    print(f"    {col}: {len(outliers_iqr)} outliers detected")
    print(f"        IQR bounds: [{lower_bound:.2f}, {upper_bound:.2f}]")
    
    # Cap outliers using IQR bounds
    df_outlier[f'{col}_iqr'] = df_outlier[col].clip(lower=lower_bound, upper=upper_bound)

print("\n4.3 Outlier treatment completed")

# ============================================
# STEP 5: FEATURE ENGINEERING
# ============================================
print("\n\nSTEP 5: Feature Engineering")
print("="*60)

df_final = df_outlier.copy()

# Feature 1: Order Value Category (based on TotalPrice)
print("\n5.1 Creating Feature 1: Order_Value_Category")
def categorize_order_value(total_price):
    if pd.isna(total_price):
        return 'Unknown'
    elif total_price < 200:
        return 'Low'
    elif total_price < 1000:
        return 'Medium'
    elif total_price < 2000:
        return 'High'
    else:
        return 'Very High'

df_final['Order_Value_Category'] = df_final['TotalPrice'].apply(categorize_order_value)
print("    Created: Order_Value_Category (Low/Medium/High/Very High)")

# Feature 2: Days Since Order
print("\n5.2 Creating Feature 2: Days_Since_Order")
reference_date = df_final['Date'].max()
df_final['Days_Since_Order'] = (reference_date - df_final['Date']).dt.days
print("    Created: Days_Since_Order")

# Feature 3: Price Per Item
print("\n5.3 Creating Feature 3: Price_Per_Item")
df_final['Price_Per_Item'] = df_final['TotalPrice'] / df_final['Quantity']
df_final['Price_Per_Item'] = df_final['Price_Per_Item'].replace([np.inf, -np.inf], np.nan)
df_final['Price_Per_Item'].fillna(df_final['Price_Per_Item'].median(), inplace=True)
print("    Created: Price_Per_Item")

# Feature 4: Cart Efficiency (Quantity vs ItemsInCart)
print("\n5.4 Creating Feature 4: Cart_Efficiency_Ratio")
df_final['Cart_Efficiency_Ratio'] = df_final['Quantity'] / df_final['ItemsInCart']
df_final['Cart_Efficiency_Ratio'] = df_final['Cart_Efficiency_Ratio'].replace([np.inf, -np.inf], 1)
df_final['Cart_Efficiency_Ratio'].fillna(1, inplace=True)
print("    Created: Cart_Efficiency_Ratio")

# Feature 5: Order Status Numeric
print("\n5.5 Creating Feature 5: Order_Status_Score")
status_mapping = {
    'Cancelled': 0,
    'Returned': 1,
    'Pending': 2,
    'Shipped': 3,
    'Delivered': 4
}
df_final['Order_Status_Score'] = df_final['OrderStatus'].map(status_mapping)
df_final['Order_Status_Score'].fillna(2, inplace=True)  # Default to Pending
print("    Created: Order_Status_Score (0=Cancelled to 4=Delivered)")

# Feature 6: Month of Order
print("\n5.6 Creating Feature 6: Order_Month")
df_final['Order_Month'] = df_final['Date'].dt.month
print("    Created: Order_Month")

# Feature 7: Day of Week
print("\n5.7 Creating Feature 7: Order_DayOfWeek")
df_final['Order_DayOfWeek'] = df_final['Date'].dt.dayofweek
print("    Created: Order_DayOfWeek (0=Monday, 6=Sunday)")

# Feature 8: Is Weekend Order
print("\n5.8 Creating Feature 8: Is_Weekend_Order")
df_final['Is_Weekend_Order'] = (df_final['Order_DayOfWeek'] >= 5).astype(int)
print("    Created: Is_Weekend_Order (1=Weekend, 0=Weekday)")

# Feature 9: Payment Method Encoding
print("\n5.9 Creating Feature 9: Payment_Method_Encoded")
payment_mapping = {
    'Cash': 0,
    'Gift Card': 1,
    'Debit Card': 2,
    'Credit Card': 3,
    'Online': 4
}
df_final['Payment_Method_Encoded'] = df_final['PaymentMethod'].map(payment_mapping)
df_final['Payment_Method_Encoded'].fillna(2, inplace=True)
print("    Created: Payment_Method_Encoded")

# Feature 10: Has Coupon
print("\n5.10 Creating Feature 10: Has_Coupon")
df_final['Has_Coupon'] = (~df_final['CouponCode'].isna() & 
                          (df_final['CouponCode'] != '')).astype(int)
print("    Created: Has_Coupon (1=Has Coupon, 0=No Coupon)")

# ============================================
# VISUALIZATION SECTION (Adding plots for the report)
# ============================================
print("\n\nGenerating Visualizations...")
print("="*60)

# Setting up the plot style to look decent
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# Plot 1: Distribution of Total Price (Histogram)
plt.figure(figsize=(10, 5))
sns.histplot(df_final['TotalPrice'], bins=50, kde=True, color='skyblue')
plt.title('Distribution of Total Order Price')
plt.xlabel('Total Price ($)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig('plot_1_price_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved plot_1_price_distribution.png")

# Plot 2: Order Status Breakdown (Bar Chart)
plt.figure(figsize=(8, 5))
status_counts = df_final['OrderStatus'].value_counts()
sns.barplot(x=status_counts.index, y=status_counts.values, palette='viridis')
plt.title('Count of Orders by Status')
plt.xlabel('Order Status')
plt.ylabel('Number of Orders')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('plot_2_order_status.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved plot_2_order_status.png")

# Plot 3: Boxplot to show outlier treatment (TotalPrice before vs after)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.boxplot(y=df['TotalPrice'], ax=axes[0], color='salmon')
axes[0].set_title('TotalPrice - BEFORE Outlier Treatment')
# Using the IQR capped version for the 'after' plot
sns.boxplot(y=df_final['TotalPrice_iqr'], ax=axes[1], color='lightgreen')
axes[1].set_title('TotalPrice - AFTER IQR Capping')
plt.tight_layout()
plt.savefig('plot_3_outlier_treatment.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved plot_3_outlier_treatment.png")

# Plot 4: New Feature - Orders per Month
plt.figure(figsize=(10, 5))
month_counts = df_final['Order_Month'].value_counts().sort_index()
sns.barplot(x=month_counts.index, y=month_counts.values, palette='magma')
plt.title('Number of Orders by Month')
plt.xlabel('Month (1=Jan, 12=Dec)')
plt.ylabel('Order Count')
plt.tight_layout()
plt.savefig('plot_4_orders_by_month.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved plot_4_orders_by_month.png")

# Plot 5: Scatter plot of Quantity vs Total Price colored by Category
plt.figure(figsize=(10, 6))
sns.scatterplot(x=df_final['Quantity'], y=df_final['TotalPrice'],
                hue=df_final['Order_Value_Category'], palette='Set2', alpha=0.7)
plt.title('Quantity vs Total Price by Order Category')
plt.xlabel('Quantity')
plt.ylabel('Total Price ($)')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig('plot_5_quantity_vs_price.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved plot_5_quantity_vs_price.png")

# ============================================
# STEP 6: FINAL DATA PREPARATION
# ============================================
print("\n\nSTEP 6: Final Data Preparation for ML")
print("="*60)

# Select features for ML model
ml_features = [
    'Quantity', 'UnitPrice', 'ItemsInCart', 
    'TotalPrice', 'Days_Since_Order', 'Price_Per_Item',
    'Cart_Efficiency_Ratio', 'Order_Status_Score', 
    'Order_Month', 'Order_DayOfWeek', 'Is_Weekend_Order',
    'Payment_Method_Encoded', 'Has_Coupon'
]

# Create ML-ready dataset
df_ml = df_final[ml_features].copy()

# Drop any remaining rows with missing values
df_ml.dropna(inplace=True)

print(f"\n6.1 Final ML dataset shape: {df_ml.shape}")
print(f"6.2 Features selected: {len(ml_features)}")
print("\n6.3 Final dataset info:")
print(df_ml.info())

print("\n6.4 Final statistical summary:")
print(df_ml.describe())

# ============================================
# STEP 7: SAVE CLEANED DATASET
# ============================================
print("\n\nSTEP 7: Saving Cleaned Dataset")
print("="*60)

# Save the final cleaned dataset
df_final.to_csv('cleaned_dataset_with_features.csv', index=False)
df_ml.to_csv('ml_ready_dataset.csv', index=False)

print("\n7.1 Saved files:")
print("    - cleaned_dataset_with_features.csv (all features)")
print("    - ml_ready_dataset.csv (ML-ready numeric features)")

# ============================================
# STEP 8: SUMMARY REPORT
# ============================================
print("\n\n" + "="*60)
print("PROJECT 1 COMPLETED - SUMMARY REPORT")
print("="*60)

print(f"\nOriginal dataset shape: {df_original.shape}")
print(f"Final ML dataset shape: {df_ml.shape}")
print(f"Records removed: {len(df_original) - len(df_ml)}")

print("\nMissing Value Handling:")
print("  - Mean imputation: UnitPrice")
print("  - Median imputation: Quantity")
print("  - KNN imputation: TotalPrice")

print("\nOutlier Treatment:")
print("  - Z-Score method applied (threshold=3)")
print("  - IQR method applied (1.5*IQR)")

print("\nNew Features Created:")
print("  1. Order_Value_Category - Categorizes order value")
print("  2. Days_Since_Order - Time-based feature")
print("  3. Price_Per_Item - Derived pricing metric")
print("  4. Cart_Efficiency_Ratio - Cart behavior metric")
print("  5. Order_Status_Score - Encoded order status")
print("  6. Order_Month - Temporal feature")
print("  7. Order_DayOfWeek - Temporal feature")
print("  8. Is_Weekend_Order - Binary temporal feature")
print("  9. Payment_Method_Encoded - Encoded payment method")
print("  10. Has_Coupon - Binary coupon feature")

print("\nVisualizations Generated:")
print("  - plot_1_price_distribution.png")
print("  - plot_2_order_status.png")
print("  - plot_3_outlier_treatment.png")
print("  - plot_4_orders_by_month.png")
print("  - plot_5_quantity_vs_price.png")

print("\n" + "="*60)
print("Dataset is now ready for machine learning algorithms!")
print("="*60)