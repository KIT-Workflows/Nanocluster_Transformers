import argparse
import sys
from pathlib import Path

import pandas as pd


def explore_data(csv_path: Path, report_path: Path):
    """
    Performs data exploration on a CSV file and generates a statistical report.

    Args:
        csv_path (Path): Path to the input CSV file.
        report_path (Path): Path to save the output text report.
    """
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found.")
        sys.exit(1)
    except Exception as e:
        print(f"An error occurred while reading the CSV file: {e}")
        sys.exit(1)

    with open(report_path, "w") as f:
        f.write(f"Data Exploration Report for: {csv_path.name}\n")
        f.write("=" * 50 + "\n\n")

        # 1. Basic Information
        f.write("1. Basic Information\n")
        f.write("-" * 20 + "\n")
        f.write(f"Number of rows: {df.shape[0]}\n")
        f.write(f"Number of columns: {df.shape[1]}\n\n")

        # 2. Data Types
        f.write("2. Data Types\n")
        f.write("-" * 20 + "\n")
        f.write(df.dtypes.to_string())
        f.write("\n\n")

        # 3. Missing Values
        f.write("3. Missing Values (per column)\n")
        f.write("-" * 20 + "\n")
        missing_values = df.isnull().sum()
        missing_values = missing_values[missing_values > 0]
        if not missing_values.empty:
            f.write(missing_values.to_string())
        else:
            f.write("No missing values found.")
        f.write("\n\n")

        # 4. Descriptive Statistics for numerical features
        f.write("4. Descriptive Statistics (Numerical Columns)\n")
        f.write("-" * 20 + "\n")
        numerical_df = df.select_dtypes(include=["number"])
        if not numerical_df.empty:
            f.write(numerical_df.describe().to_string())
        else:
            f.write("No numerical columns found.")
        f.write("\n\n")

        # Skewness
        if not numerical_df.empty:
            f.write("Skewness of numerical columns:\n")
            f.write(numerical_df.skew().to_string())
            f.write("\n\n")

        # 5. Value Counts for categorical features
        f.write("5. Value Counts (Categorical Columns)\n")
        f.write("-" * 20 + "\n")
        categorical_df = df.select_dtypes(include=["object", "category"])
        if not categorical_df.empty:
            for col in categorical_df.columns:
                f.write(f"--- Column: {col} ---\n")
                f.write(f"Number of unique values: {df[col].nunique()}\n")
                f.write(df[col].value_counts().to_string())
                f.write("\n\n")
        else:
            f.write("No categorical columns found.")
        f.write("\n\n")

        # 6. Correlation Matrix for numerical features
        f.write("6. Correlation Matrix (Numerical Columns)\n")
        f.write("-" * 20 + "\n")
        if not numerical_df.empty:
            correlation_matrix = numerical_df.corr()
            f.write(correlation_matrix.to_string())
        else:
            f.write("No numerical columns to calculate correlation.")
        f.write("\n\n")

    print(f"Statistical report saved to {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Perform data exploration on a tabular CSV dataset."
    )
    parser.add_argument("csv_file", type=str, help="Path to the input CSV file.")
    parser.add_argument(
        "--output",
        type=str,
        default="statistical_report.txt",
        help="Path to save the output report file.",
    )

    args = parser.parse_args()

    csv_path = Path(args.csv_file)
    report_path = Path(args.output)

    explore_data(csv_path, report_path) 