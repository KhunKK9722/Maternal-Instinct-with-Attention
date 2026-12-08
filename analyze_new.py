import pandas as pd

def analyze_target(csv_file, label):
    df = pd.read_csv(csv_file)
    target_vals = df['m0_target_child'].unique()
    print(f"{label}: Unique target values: {target_vals}")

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

print("=== Analysis of favoritism=0.2 (should favor C0, targeting ~80% C0) ===")
analyze_target("favoritism_0_2.csv", "Favoritism 0.2")

print("=== Analysis of favoritism=-0.2 (should favor C1, targeting ~80% C1) ===")
analyze_target("favoritism_neg_0_2.csv", "Favoritism -0.2")