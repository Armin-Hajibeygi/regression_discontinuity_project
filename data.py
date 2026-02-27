import pandas as pd
import glob
import os

# 1. Define the folder and file paths
folder_name = "Kickstarter_2026-02-12T03_20_22_018Z"
file_pattern = os.path.join(folder_name, "*.csv")
all_files = glob.glob(file_pattern)
print(f"Found {len(all_files)} CSV files in '{folder_name}'.")

# 2. Read and append all CSVs
df_list = []

for file in all_files:
    try:
        df = pd.read_csv(file, low_memory=False)
        df_list.append(df)
        print(f"Loaded: {os.path.basename(file)}")
    except Exception as e:
        print(f"Error loading {file}: {e}")

# 3. Concatenate into a single DataFrame
final_df = pd.concat(df_list, ignore_index=True)

# 4. Clean up duplicates
initial_rows = len(final_df)
if 'id' in final_df.columns:
    final_df = final_df.drop_duplicates(subset=['id'])
final_rows = len(final_df)
print(f"\nDropped {initial_rows - final_rows} duplicate rows.")

# 5. Export the final dataset
output_filename = "kickstarter_data.csv"
final_df.to_csv(output_filename, index=False)

print(f"\nSuccess! All files merged. Saved as '{output_filename}' with {final_rows} unique projects.")