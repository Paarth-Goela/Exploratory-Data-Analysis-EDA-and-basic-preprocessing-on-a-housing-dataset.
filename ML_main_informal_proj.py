#!/usr/bin/env python3


import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler, RobustScaler, PowerTransformer, QuantileTransformer

plt.rcParams['figure.figsize'] = (10,5)
sns.set(style='whitegrid')

DATA_PATH = 'housing.csv'
CLEANED_PATH = 'housing_cleaned.csv'

def load_and_clean_data(path=DATA_PATH):
    if not os.path.exists(path):
        print(f"ERROR: dataset file not found at: {path}")
        sys.exit(1)
    df = pd.read_csv(path)
    # Basic imputation: median for numeric, mode for categorical usage
    for col in df.columns:
        if df[col].isnull().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col].fillna(df[col].median(), inplace=True)
            else:
                mode = df[col].mode()
                df[col].fillna(mode.iloc[0] if not mode.empty else 'Unknown', inplace=True)
    # Drop duplicates to remover redundancy
    df = df.drop_duplicates().reset_index(drop=True)
    return df

def show_summary_table(df):
    desc = df.describe(include='all').T
    desc['median'] = df.median(numeric_only=True)
    cols = ['count','mean','median','std','min','25%','50%','75%','max']
    cols = [c for c in cols if c in desc.columns]
    print(desc[cols])

def plot_summary_bar(df):
    numeric = df.select_dtypes(include=[np.number])
    summary = pd.DataFrame({
        'min': numeric.min(),
        'max': numeric.max(),
        'mean': numeric.mean(),
        'median': numeric.median(),
        'std': numeric.std()
    })
    summary = summary.sort_values('mean', ascending=False)
    summary[['min','max','mean','median','std']].plot(kind='bar', figsize=(14,6))
    plt.title('Summary stats (min, max, mean, median, std)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

def missing_value_report(df):
    mv = pd.DataFrame({
        'missing_count': df.isnull().sum(),
        'missing_percent': df.isnull().mean() * 100
    })
    mv = mv[mv['missing_count'] > 0]
    if mv.empty:
        print("No missing values found.")
    else:
        print(mv)

def plot_missing_before_after(df):
    cols_with_na = df.columns[df.isnull().any()].tolist()
    if not cols_with_na:
        print("No missing values to plot (data already imputed on load).")
        return
    for col in cols_with_na:
        plt.figure(figsize=(12,4))
        plt.subplot(1,2,1)
        sns.histplot(df[col], kde=True)
        plt.title(f'Before imputation: {col} (original data may still have NaNs)')
        filled = df[col].fillna(df[col].median() if pd.api.types.is_numeric_dtype(df[col]) else df[col].mode().iloc[0])
        plt.subplot(1,2,2)
        sns.histplot(filled, kde=True)
        plt.title(f'After imputation (median/mode): {col}')
        plt.tight_layout()
        plt.show()

def plot_geo_scatter(df):
    if 'longitude' not in df.columns or 'latitude' not in df.columns:
        print("longitude/latitude columns not found.")
        return
    plt.figure(figsize=(10,8))
    sc = plt.scatter(df['longitude'], df['latitude'], c=df.get('median_house_value', df.index), cmap='viridis', alpha=0.6)
    plt.colorbar(sc, label='median_house_value (or index)')
    plt.xlabel('Longitude')
    plt.ylabel('Latitude')
    plt.title('Geographic scatter plot (colour = median_house_value)')
    plt.gca().invert_xaxis()
    plt.show()

def custom_observations(df):
    print("Examples:")
    if 'total_bedrooms' in df.columns:
        print("Count houses with total_bedrooms < 1500:", df[df['total_bedrooms'] < 1500].shape[0])
    if 'median_income' in df.columns:
        print("Count houses with median_income > 10:", df[df['median_income'] > 10].shape[0])
    # Histogram of median_house_value
    if 'median_house_value' in df.columns:
        plt.figure(figsize=(10,4))
        sns.histplot(df['median_house_value'], bins=50, kde=True)
        plt.title('Distribution of median_house_value')
        plt.show()
    # ocean_proximity counts
    if 'ocean_proximity' in df.columns:
        plt.figure(figsize=(8,4))
        sns.countplot(y='ocean_proximity', data=df, order=df['ocean_proximity'].value_counts().index)
        plt.title('Counts of ocean_proximity categories')
        plt.show()

def grouped_stats(df):
    if 'ocean_proximity' not in df.columns:
        print("ocean_proximity not present in dataset.")
        return
    grouped = df.groupby('ocean_proximity').agg(['mean','median','std','count'])
    # print a summary
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        print(grouped.head(20))

def plot_correlation_heatmap(df):
    corr = df.select_dtypes(include=[np.number]).corr()
    plt.figure(figsize=(12,10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', linewidths=.5)
    plt.title('Correlation Heatmap')
    plt.show()

def plot_boxplots(df):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        print("No numeric columns found.")
        return
    for i in range(0, len(numeric_cols), 4):
        subset = numeric_cols[i:i+4]
        plt.figure(figsize=(4*len(subset),4))
        sns.boxplot(data=df[subset], orient='v')
        plt.title(f'Boxplots for {subset}')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

def premium_house_plots(df):
    if 'median_house_value' not in df.columns:
        print("median_house_value not in dataset")
        return
    top_10_pct = df['median_house_value'].quantile(0.9)
    premium = df[df['median_house_value'] >= top_10_pct]
    print("Premium houses count:", len(premium))
    if 'ocean_proximity' in df.columns:
        plt.figure(figsize=(8,5))
        sns.boxplot(x='ocean_proximity', y='median_house_value', data=premium)
        plt.title('Premium houses: median_house_value by ocean_proximity')
        plt.xticks(rotation=45)
        plt.show()
    if 'total_rooms' in df.columns:
        df['cost_per_room'] = df['median_house_value'] / (df['total_rooms'].replace(0, np.nan))
        plt.figure(figsize=(8,5))
        sns.boxplot(x='ocean_proximity' if 'ocean_proximity' in df.columns else None, y='cost_per_room', data=premium)
        plt.title('Premium houses: cost_per_room by ocean_proximity')
        plt.xticks(rotation=45)
        plt.show()

def analyze_selected_column(df):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    print("Numeric columns available:", numeric_cols)
    col = input("Enter the numeric column to analyze: ").strip()
    if col not in numeric_cols:
        print("Invalid column name or not numeric. Try again.")
        return
    fig, axes = plt.subplots(1,3, figsize=(18,5))
    sns.kdeplot(df[col].dropna(), ax=axes[0])
    axes[0].set_title(f'KDE of {col}')
    sns.boxplot(x=df[col], ax=axes[1])
    axes[1].set_title(f'Boxplot of {col}')
    axes[2].scatter(df[col], df.get('median_house_value', pd.Series(np.nan, index=df.index)), alpha=0.5)
    axes[2].set_xlabel(col)
    axes[2].set_ylabel('median_house_value')
    axes[2].set_title(f'{col} vs median_house_value')
    plt.tight_layout()
    plt.show()

def outlier_detection_plot(df):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    print("Numeric columns available:", numeric_cols)
    col = input("Enter the numeric column to detect outliers on: ").strip()
    if col not in numeric_cols:
        print("Invalid column name or not numeric. Try again.")
        return
    arr = df[col].dropna()
    mean = arr.mean(); std = arr.std()
    lower = mean - 2*std; upper = mean + 2*std
    outliers = df[(df[col] < lower) | (df[col] > upper)]
    print(f"Lower bound: {lower:.2f}, Upper bound: {upper:.2f}, Outliers found: {len(outliers)}")
    plt.figure(figsize=(10,4))
    sns.histplot(df[col], bins=50, kde=True)
    plt.axvline(lower, color='red', linestyle='--', label=f'Lower ({lower:.2f})')
    plt.axvline(upper, color='red', linestyle='--', label=f'Upper ({upper:.2f})')
    plt.legend()
    plt.title(f'Distribution and outlier bounds for {col}')
    plt.show()

def feature_scaling_comparison(df):
    target = 'median_house_value'
    X = df.drop(columns=[target], errors='ignore')
    X_for_scaling = X.copy()
    for col in X_for_scaling.select_dtypes(include=['object']).columns:
        X_for_scaling[col] = LabelEncoder().fit_transform(X_for_scaling[col].astype(str))
    num_cols = X_for_scaling.select_dtypes(include=[np.number]).columns.tolist()
    X_num = X_for_scaling[num_cols].fillna(0)
    if not num_cols:
        print("No numeric columns for scaling.")
        return
    mm = MinMaxScaler(); sc = StandardScaler()
    X_mm = mm.fit_transform(X_num); X_sc = sc.fit_transform(X_num)
    X_mm_df = pd.DataFrame(X_mm, columns=num_cols); X_sc_df = pd.DataFrame(X_sc, columns=num_cols)
    print("MinMaxScaler ranges (sample):")
    print(pd.DataFrame({'min': X_mm_df.min(), 'max': X_mm_df.max()}).head())
    print("\nStandardScaler sample stats (mean,std):")
    print(pd.DataFrame({'mean': X_sc_df.mean(), 'std': X_sc_df.std()}).head())
    feat = input(f"Enter a feature to compare scaling (default '{num_cols[0]}'): ").strip() or num_cols[0]
    if feat not in num_cols:
        print("Feature not found. Showing example:", num_cols[0])
        feat = num_cols[0]
    print(f"\nOriginal range for {feat}: {X_num[feat].min()} to {X_num[feat].max()}")
    print(f"MinMax range for {feat}: {X_mm_df[feat].min()} to {X_mm_df[feat].max()}")
    print(f"Standard (mean,std) for {feat}: {X_sc_df[feat].mean():.4f}, {X_sc_df[feat].std():.4f}")

def save_cleaned_dataset(df):
    df.to_csv(CLEANED_PATH, index=False)
    print("Cleaned dataset saved to:", CLEANED_PATH)

def print_menu():
    print("\n===== ML Assignment 1 — Interactive Menu =====")
    print("1. Summary statistics table")
    print("2. Summary statistics bar plot")
    print("3. Missing values report")
    print("4. Missing values before/after plot (if any)")
    print("5. Geographic scatter plot (longitude vs latitude)")
    print("6. Custom observations & plots (examples)")
    print("7. Grouped statistics by ocean_proximity")
    print("8. Correlation heatmap")
    print("9. Boxplots for numerical features")
    print("10. Premium houses plots (top 10%)")
    print("11. KDE + Boxplot + Scatter for selected column")
    print("12. Outlier detection (±2 std) for selected column")
    print("13. Feature scaling comparison (MinMax vs Standard)")
    print("14. Save cleaned dataset to file")
    print("0. Exit")

def main():
    df = load_and_clean_data()
    print("Data loaded and preprocessed (missing values imputed, duplicates removed).")
    while True:
        print_menu()
        choice = input("Enter option number: ").strip()
        if choice == '0':
            print("Exiting. Goodbye!")
            break
        try:
            if choice == '1':
                show_summary_table(df)
            elif choice == '2':
                plot_summary_bar(df)
            elif choice == '3':
                missing_value_report(df)
            elif choice == '4':
                plot_missing_before_after(df)
            elif choice == '5':
                plot_geo_scatter(df)
            elif choice == '6':
                custom_observations(df)
            elif choice == '7':
                grouped_stats(df)
            elif choice == '8':
                plot_correlation_heatmap(df)
            elif choice == '9':
                plot_boxplots(df)
            elif choice == '10':
                premium_house_plots(df)
            elif choice == '11':
                analyze_selected_column(df)
            elif choice == '12':
                outlier_detection_plot(df)
            elif choice == '13':
                feature_scaling_comparison(df)
            elif choice == '14':
                save_cleaned_dataset(df)
            else:
                print("Invalid choice. Enter a number from the menu.")
        except Exception as e:
            print("An error occurred:", str(e))

if __name__ == '__main__':
    main()
