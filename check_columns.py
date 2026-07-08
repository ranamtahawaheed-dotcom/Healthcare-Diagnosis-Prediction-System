import pandas as pd

df = pd.read_csv('Healthcare_dataset.csv')

print("Column names in your dataset:")
print("="*40)
for col in df.columns:
    print(f"  - {col}")