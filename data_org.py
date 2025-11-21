import pandas as pd

import numpy as np



def load_and_organize_data(csv_path):
    """
    Load CSV and organize data:
    - Filter TELE data where system_state == 1
    - Filter DATA data where system_flags == 1
    - For each TELE point, add x,y,z from the most recent DATA point before it
    """
    
    print("Loading CSV file...")
    # Read the CSV with proper handling of the multi-line header
    df = pd.read_csv(csv_path, skipinitialspace=True, low_memory=False)
    
    # Add original row index to track position in CSV
    df['csv_row_index'] = df.index
    
    # The first column name is "DATA " but it contains the row type (DATA, TELE, RAW, RL)
    type_col = df.columns[0]
    time_col = df.columns[1]
    
    # Filter TELE rows where system_state == 1
    print("Filtering TELE data (system_state == 1)...")
    tele_mask = df[type_col].str.strip() == 'TELE'
    tele_data = df[tele_mask].copy()
    
    # Skip header row (where time column == "time  ")
    tele_data = tele_data[tele_data[time_col] != 'time  '].copy()
    
    # TELE has these columns: type, time, qx,qy,qz,qw, ax,ay,az, wx,wy,wz, mpos,mvel, system_state
    # Extract first 15 columns and rename
    tele_cols = ['type', 'time', 'qx', 'qy', 'qz', 'qw', 'ax', 'ay', 'az', 
                 'wx', 'wy', 'wz', 'mpos', 'mvel', 'system_state', 'csv_row_index']
    tele_data_clean = pd.DataFrame()
    for i, col_name in enumerate(tele_cols[:-1]):
        tele_data_clean[col_name] = tele_data.iloc[:, i]
    tele_data_clean['csv_row_index'] = tele_data['csv_row_index']
    tele_data = tele_data_clean
    
    # Convert system_state to numeric, handling any potential issues
    tele_data['system_state'] = pd.to_numeric(tele_data['system_state'], errors='coerce')
    tele_data = tele_data[tele_data['system_state'] == 1].copy().reset_index(drop=True)
    
    print(f"Found {len(tele_data)} TELE rows with system_state == 1")
    
    # Filter DATA rows where system_flags == 1
    print("Filtering DATA data (system_flags == 1)...")
    data_mask = df[type_col].str.strip() == 'DATA'
    data_rows = df[data_mask].copy()
    
    # Skip header row
    data_rows = data_rows[data_rows[time_col] != 'time  '].copy()
    
    # Extract relevant columns from DATA and keep csv_row_index
    data_cols = ['type', 'time', 'x', 'y', 'z', 'vx', 'vy', 'vz', 
                 'qx_data', 'qy_data', 'qz_data', 'qw_data', 
                 'wx_data', 'wy_data', 'wz_data', 
                 'joystick0', 'joystick1', 'system_flags', 'csv_row_index']
    data_clean = pd.DataFrame()
    for i, col_name in enumerate(data_cols[:-1]):
        data_clean[col_name] = data_rows.iloc[:, i]
    data_clean['csv_row_index'] = data_rows['csv_row_index']
    data_rows = data_clean
    
    # Convert system_flags to numeric
    data_rows['system_flags'] = pd.to_numeric(data_rows['system_flags'], errors='coerce')
    data_rows = data_rows[data_rows['system_flags'] == 1].copy()
    
    print(f"Found {len(data_rows)} DATA rows with system_flags == 1")
    
    # Convert time columns to numeric for both dataframes
    tele_data['time'] = pd.to_numeric(tele_data['time'], errors='coerce')
    
    print("Merging DATA x,y,z to TELE rows based on row order in CSV...")
    
    # For each TELE row, find the most recent DATA row that appears before it in the CSV
    data_xyz = []
    
    # Sort data_rows by csv_row_index for efficient lookup
    data_rows = data_rows.sort_values('csv_row_index').reset_index(drop=True)
    
    for idx, tele_row in tele_data.iterrows():
        tele_csv_idx = tele_row['csv_row_index']
        
        # Find DATA rows that appear before this TELE row in the original CSV
        data_before = data_rows[data_rows['csv_row_index'] < tele_csv_idx]
        
        if len(data_before) > 0:
            # Get the last DATA row before this TELE row (the one with highest csv_row_index)
            last_data = data_before.iloc[-1]
            data_xyz.append({
                'x': last_data['x'],
                'y': last_data['y'],
                'z': last_data['z']
            })
        else:
            data_xyz.append({'x': np.nan, 'y': np.nan, 'z': np.nan})
    
    # Add x, y, z columns to tele_data
    xyz_df = pd.DataFrame(data_xyz)
    result = pd.concat([tele_data, xyz_df], axis=1)
    
    # Drop the 'type' and 'csv_row_index' columns
    result = result.drop(['type', 'csv_row_index'], axis=1)
    
    print(f"\nFinal dataframe shape: {result.shape}")
    print(f"Columns: {list(result.columns)}")
    
    return result


if __name__ == "__main__":
    # Load and organize the data
    csv_path = "251120_01_44.csv"
    
    result_df = load_and_organize_data(csv_path)
    
    # Display some statistics
    print("\n" + "="*60)
    print("Data Summary:")
    print("="*60)
    print(f"Total rows: {len(result_df)}")
    print(f"Rows with valid x,y,z: {result_df['x'].notna().sum()} ({result_df['x'].notna().sum()/len(result_df)*100:.1f}%)")
    print(f"Rows with missing x,y,z: {result_df['x'].isna().sum()} ({result_df['x'].isna().sum()/len(result_df)*100:.1f}%)")
    print(f"\nFirst few rows with valid x,y,z:")
    print(result_df[result_df['x'].notna()].head(5))
    
    # Save full dataset
    output_path = "organized_data.csv"
    result_df.to_csv(output_path, index=False)
    print(f"\n✓ Full organized data saved to: {output_path}")
    
    # Also save version with only rows that have x,y,z data
    result_with_xyz = result_df[result_df['x'].notna()].copy()
    output_path_xyz = "organized_data_with_xyz.csv"
    result_with_xyz.to_csv(output_path_xyz, index=False)
    print(f"✓ Data with x,y,z only saved to: {output_path_xyz} ({len(result_with_xyz)} rows)")
