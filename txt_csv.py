import pandas as pd

# Path to your .txt file
txt_file = "list_attr_celeba.txt"
csv_file = "list_attr_celeba_25k.csv"

with open(txt_file, "r") as f:
    lines = f.readlines()

# Second line = column names
columns = ["image_id"] + lines[1].split()

# Data lines (from 3rd line onward)
data = [line.strip().split() for line in lines[2:25002]]  # 25k rows only

# Convert to DataFrame
df = pd.DataFrame(data, columns=columns)

# Save as CSV
df.to_csv(csv_file, index=False)

print(f"Saved {csv_file} with shape {df.shape}")
