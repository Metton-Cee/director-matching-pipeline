"""
L2 Voter Data Pre-processing
Author: Mintong Cai
Date: 2026-03-15

Description:
This script is designed to be executed as a Slurm Array Job. Instead of processing 
a massive national database sequentially, the HPC cluster will spawn multiple 
instances of this script simultaneously. 

Each instance receives a unique Task ID ($SLURM_ARRAY_TASK_ID), systematically 
selects one state's compressed ZIP file, processes the raw data out-of-core 
in memory-efficient chunks, and exports a standardized Parquet file for downstream 
econometric crosswalks and fuzzy matching.
"""

import os
import sys
import argparse
import zipfile
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

# =============================================================================
# 1. Environment Configuration & Initialization
# =============================================================================
load_dotenv()

BASE_DIR = os.getenv("BASE_DATA_DIR")
if not BASE_DIR:
    raise ValueError("Critical Error: BASE_DATA_DIR is not set in the .env file.")

base_path = Path(BASE_DIR)
RAW_DIR = base_path / "raw" / "l2_national"
INTER_DIR = base_path / "inter" / "l2_processed"

# Ensure output directory exists
INTER_DIR.mkdir(parents=True, exist_ok=True)

# Standardized columns to extract for matching
TARGET_COLS = [
    'LALVOTERID', 'Voters_FirstName', 'Voters_LastName', 
    'Residence_Addresses_State', 'Voters_BirthDate', 
]
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 250000))

# =============================================================================
# 2. Main Processing Function
# =============================================================================
def main():
    # 1. Parse the SLURM Array Task ID from command line arguments
    parser = argparse.ArgumentParser(description="Process a single state from the L2 database.")
    parser.add_argument("--task_id", type=int, required=True, help="Slurm Array Task ID (1-based index)")
    args = parser.parse_args()
    
    task_index = args.task_id - 1  # Convert 1-based SLURM ID to 0-based Python list index

    # 2. Safely locate all state ZIP files
    try:
        all_files = sorted([f for f in os.listdir(RAW_DIR) if f.endswith('.zip')])
    except FileNotFoundError:
        print(f"Error: Raw data directory not found at {RAW_DIR}")
        sys.exit(1)

    if not all_files:
        print("Error: No ZIP files found in the raw directory.")
        sys.exit(1)

    # Validate task index against available files
    if task_index >= len(all_files) or task_index < 0:
        print(f"Error: Task ID {args.task_id} is out of bounds. Only {len(all_files)} files found.")
        sys.exit(1)

    # 3. Identify the specific file assigned to this compute node
    target_filename = all_files[task_index]
    target_filepath = RAW_DIR / target_filename
    state_abbr = target_filename.split('_')[0][:2].upper() # Extract state code, e.g., 'CA' from 'CA_Voter.zip'

    print(f"--- Node Assigned Task ID: {args.task_id} ---")
    print(f"Target State File: {target_filename}")
    
    # 4. Out-of-Core Processing (Chunking) for the assigned state
    processed_chunks = []
    
    try:
        with zipfile.ZipFile(target_filepath, 'r') as z:
            # Locate the primary data file within the ZIP
            data_filename = next((name for name in z.namelist() if name.lower().endswith(('.csv', '.tab', '.txt'))), None)
            
            if not data_filename:
                raise ValueError(f"No valid CSV/TAB file found inside {target_filename}")

            with z.open(data_filename) as f:
                # Detect separator (L2 often uses tabs)
                sep = '\t' if data_filename.endswith('.tab') else ','
                
                chunk_iterator = pd.read_csv(
                    f, sep=sep, chunksize=CHUNK_SIZE, usecols=TARGET_COLS,
                    dtype=str, on_bad_lines='skip', encoding_errors='ignore'
                )
                
                print(f"Streaming data for {state_abbr} in chunks of {CHUNK_SIZE}...")
                for chunk in chunk_iterator:
                    chunk = chunk.fillna('')
                    
                    # Standardize Date of Birth for crosswalks
                    chunk['dob_dt'] = pd.to_datetime(chunk['Voters_BirthDate'], errors='coerce')
                    chunk['standardized_dob'] = chunk['dob_dt'].dt.strftime('%Y-%m-%d')
                    
                    # Clean Names
                    chunk['clean_last_name'] = chunk['Voters_LastName'].str.upper().str.strip()
                    
                    # Drop temporary date object to save memory
                    chunk = chunk.drop(columns=['dob_dt', 'Voters_BirthDate'])
                    
                    processed_chunks.append(chunk)

    except Exception as e:
        print(f"Critical Failure processing {target_filename}: {e}")
        sys.exit(1)

    # 5. Export Processed State Data
    if not processed_chunks:
        print(f"Warning: No valid records processed for {state_abbr}.")
    else:
        state_df = pd.concat(processed_chunks, ignore_index=True)
        
        # Output as Parquet (Highly efficient columnar storage for downstream Stata/R use)
        out_file = INTER_DIR / f"{state_abbr}_processed.parquet"
        state_df.to_parquet(out_file, engine='pyarrow', index=False)
        print(f"Success: Task {args.task_id} completed. Exported {len(state_df)} records to {out_file.name}")

if __name__ == "__main__":
    main()