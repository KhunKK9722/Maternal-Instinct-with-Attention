import pandas as pd
import sys

def analyze_target(csv_file, label):
    df = pd.read_csv(csv_file)
    # m0_target_child: 'C0' for C0, 'C1' for C1, possibly NaN for none?
    # Let's check unique values
    target_vals = df['m0_target_child'].unique()
    print(f"{label}: Unique target values: {target_vals}")

    # Count selections for each child (excluding NaN if any)
    valid_targets = df['m0_target_child'].dropna()

    if len(valid_targets) == 0:
        print("  No valid targets found")
        return

    c0_count = (valid_targets == 'C0').sum()
    c1_count = (valid_targets == 'C1').sum()
    total = len(valid_targets)

    print(f"  C0 target percentage: {c0_count/total*100:.1f}%")
    print(f"  C1 target percentage: {c1_count/total*100:.1f}%")
    print(f"  Total valid target selections: {total}")
    print()

# Analyze both files
print("=== Analysis of favoritism=0.0 (should favor C0) ===")
analyze_target("test_favoritism_zero.csv", "Favoritism 0.0")

print("=== Analysis of favoritism=-0.6 (should favor C1) ===")
analyze_target("test_favoritism_neg_point_six.csv", "Favoritism -0.6")