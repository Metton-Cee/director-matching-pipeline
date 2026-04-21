import os
import sys
import argparse
import pandas as pd
from pathlib import Path
from rapidfuzz import fuzz
from tqdm import tqdm
from dotenv import load_dotenv

# =============================================================================
# Stage 2: Director-Voter Record Linkage
#
# Pipeline position: Downstream of 01_preprocess_l2.py
#
# Logic:
#   1. Each SLURM array node is assigned one state's preprocessed parquet file.
#   2. A blocking join is performed on (last_name + date_of_birth) to generate
#      a tractable candidate set — this eliminates 99%+ of impossible pairs.
#   3. Within each candidate pair, a RapidFuzz token ratio is computed on the
#      first name to handle nicknames, initials, and transcription noise.
#   4. Only pairs exceeding FIRSTNAME_THRESHOLD are retained.
#   5. Per-director deduplication keeps only the highest-scoring voter match.
#
# Input:  inter/l2_processed/<STATE>_processed.parquet  (from Stage 1)
#         raw/boardex/dir_fullinfo_cleaned.csv           (director panel)
# Output: output/match_results/<STATE>_matched.csv
# =============================================================================

load_dotenv()

# --- Path Configuration (resolved from .env) ---------------------------------
BASE_DIR = os.getenv("BASE_DATA_DIR")
if not BASE_DIR:
    raise ValueError("BASE_DATA_DIR is not set in .env")

base_path      = Path(BASE_DIR)
INTER_DIR      = base_path / "inter"  / "l2_processed"
BOARDEX_FILE   = base_path / "raw"    / "boardex" / "dir_fullinfo_cleaned.csv"
OUTPUT_DIR     = base_path / "output" / "match_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --- Matching Hyperparameters ------------------------------------------------
# Minimum RapidFuzz ratio for a first-name pair to be considered a true match.
# 75 is a practical lower bound: it allows "ROBERT"/"ROB" but rejects "JOHN"/"JANE".
FIRSTNAME_THRESHOLD = int(os.getenv("FIRSTNAME_THRESHOLD", 75))


# =============================================================================
# Helper: First-Name Similarity
# =============================================================================
def compute_firstname_score(first_boardex: str, first_l2: str) -> float:
    """
    Returns a similarity score in [0, 100] between two first-name strings.

    Scoring rules (applied in priority order):
      - Either name missing → 0.0  (no evidence to match on)
      - Prefix relationship (e.g. "JIM" / "JIMMY") → 100.0 (treat as identical)
      - Otherwise → RapidFuzz character-level ratio
    """
    f1, f2 = str(first_boardex).upper().strip(), str(first_l2).upper().strip()
    if not f1 or not f2:
        return 0.0
    if f1.startswith(f2) or f2.startswith(f1):
        return 100.0
    return fuzz.ratio(f1, f2)


# =============================================================================
# Main
# =============================================================================
def main():
    # -------------------------------------------------------------------------
    # 1. Parse SLURM Array Task ID
    # -------------------------------------------------------------------------
    parser = argparse.ArgumentParser(
        description="Stage 2: Match BoardEx directors to L2 voter records for one state."
    )
    parser.add_argument(
        "--task_id", type=int, required=True,
        help="SLURM array task ID (1-based). Selects which state parquet to process."
    )
    args = parser.parse_args()
    task_index = args.task_id - 1  # Convert to 0-based list index

    # -------------------------------------------------------------------------
    # 2. Resolve the target state parquet file for this node
    # -------------------------------------------------------------------------
    all_parquets = sorted(INTER_DIR.glob("*_processed.parquet"))

    if not all_parquets:
        print(f"Error: No processed parquet files found in {INTER_DIR}")
        sys.exit(1)

    if task_index < 0 or task_index >= len(all_parquets):
        print(f"Error: task_id {args.task_id} out of range. "
              f"Found {len(all_parquets)} state files.")
        sys.exit(1)

    parquet_path = all_parquets[task_index]
    # Extract two-letter state abbreviation from filename, e.g. "CA_processed.parquet" → "CA"
    state_abbr   = parquet_path.stem.split("_")[0].upper()

    print(f"--- SLURM Task {args.task_id} | State: {state_abbr} ---")
    print(f"Voter file : {parquet_path.name}")

    # -------------------------------------------------------------------------
    # 3. Load and filter BoardEx director panel
    #    Keep directors whose recorded state matches the current state OR whose
    #    state field is blank (state unknown — keep for broader coverage).
    # -------------------------------------------------------------------------
    print("Loading BoardEx director panel...")
    bx_df = pd.read_csv(BOARDEX_FILE, sep='\t', dtype=str).fillna('')

    bx_df['state_filling'] = bx_df['state_filling'].str.upper().str.strip()
    bx_df = bx_df[
        (bx_df['state_filling'] == state_abbr) |
        (bx_df['state_filling'] == '')
    ].copy()

    if bx_df.empty:
        print(f"No directors found for state {state_abbr}. Exiting.")
        sys.exit(0)

    # Standardize blocking keys on the BoardEx side
    bx_df['dob_dt']    = pd.to_datetime(bx_df['dob'], errors='coerce')
    bx_df['_join_dob'] = bx_df['dob_dt'].dt.strftime('%Y-%m-%d')
    bx_df              = bx_df.dropna(subset=['_join_dob'])  # DOB required for blocking

    bx_df['_join_last'] = bx_df['last_name'].str.upper().str.strip()
    bx_df['_first_bx']  = bx_df['first_name'].str.upper().str.strip()

    print(f"Directors to match in {state_abbr}: {len(bx_df)}")

    # -------------------------------------------------------------------------
    # 4. Load pre-processed voter parquet (output of Stage 1)
    #    Stage 1 already standardized: clean_last_name, standardized_dob
    # -------------------------------------------------------------------------
    print(f"Loading voter parquet for {state_abbr}...")
    voter_df = pd.read_parquet(parquet_path)

    # Rename Stage 1 output columns to match the blocking key names used here
    voter_df = voter_df.rename(columns={
        'standardized_dob' : '_join_dob',
        'clean_last_name'  : '_join_last',
        'Voters_FirstName' : '_first_l2',
    })
    voter_df['_first_l2'] = voter_df['_first_l2'].str.upper().str.strip()

    print(f"Voter records loaded: {len(voter_df):,}")

    # -------------------------------------------------------------------------
    # 5. Blocking join: exact match on (last_name, date_of_birth)
    #    This is the core scalability mechanism — the full cross-product of
    #    directors × voters is never materialized. Only pairs that share both
    #    a last name and a birthdate enter the fuzzy scoring stage.
    # -------------------------------------------------------------------------
    print("Running blocking join on (last_name × date_of_birth)...")
    candidates = pd.merge(
        bx_df, voter_df,
        on=['_join_last', '_join_dob'],
        how='inner'
    )

    if candidates.empty:
        print(f"No candidate pairs found for {state_abbr} after blocking join.")
        out_file = OUTPUT_DIR / f"{state_abbr}_matched.csv"
        pd.DataFrame(columns=['id_n', 'LALVOTERID', 'match_score']).to_csv(
            out_file, index=False, encoding='utf-8-sig'
        )
        sys.exit(0)

    print(f"Candidate pairs after blocking: {len(candidates):,} — proceeding to fuzzy scoring.")

    # -------------------------------------------------------------------------
    # 6. Fuzzy first-name scoring
    #    Applied row-wise only on the (much smaller) candidate set.
    # -------------------------------------------------------------------------
    tqdm.pandas(desc=f"Scoring first names [{state_abbr}]")
    candidates['match_score'] = candidates.progress_apply(
        lambda r: compute_firstname_score(r['_first_bx'], r['_first_l2']),
        axis=1
    )

    # Retain only pairs above the similarity threshold
    matched = candidates[candidates['match_score'] >= FIRSTNAME_THRESHOLD].copy()
    print(f"Pairs above threshold ({FIRSTNAME_THRESHOLD}): {len(matched):,}")

    # -------------------------------------------------------------------------
    # 7. Deduplication: one best voter match per director (id_n)
    #    If multiple voters pass the threshold for the same director, keep the
    #    highest-scoring one. This enforces a 1-to-1 director → voter mapping.
    # -------------------------------------------------------------------------
    matched = (
        matched
        .sort_values(by=['id_n', 'match_score'], ascending=[True, False])
        .drop_duplicates(subset=['id_n'], keep='first')
    )

    # -------------------------------------------------------------------------
    # 8. Export
    # -------------------------------------------------------------------------
    out_file = OUTPUT_DIR / f"{state_abbr}_matched.csv"
    matched[['id_n', 'LALVOTERID', 'match_score']].to_csv(
        out_file, index=False, encoding='utf-8-sig'
    )
    print(f"Done. {len(matched)} matched directors saved → {out_file.name}")


if __name__ == "__main__":
    main()
