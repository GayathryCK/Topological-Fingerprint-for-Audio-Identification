import os
import pandas as pd

# ================================
#   SETTINGS
# ================================
WAV_DIR = "deezer_previews_wav"
OUTPUT_DATASET = "dataset_originals.csv"
OUTPUT_GROUPS = "all_original_groups.csv"
CSV_SELECTED = "selected_for_obf.csv"

OBF_TYPES = [
    "pitch", "tempo", "lowpass", "highpass",
    "whitenoise", "pinknoise", "reverb"
]

def prepare_dataset():
    print("\n===== PREPARING SOLID DATASET (NEW PLAN) =====")

    wav_files = sorted([
        f for f in os.listdir(WAV_DIR)
        if f.lower().endswith(".wav")
    ])

    if len(wav_files) == 0:
        print("❌ No WAV files found in", WAV_DIR)
        return

    print(f"Found {len(wav_files)} WAV files.")

    dataset_rows = []
    groups_rows = []
    selected_obf_rows = []

    for idx, fname in enumerate(wav_files):
        full_path = os.path.join(WAV_DIR, fname)
        track_id = fname.replace(".wav", "")

        # Save dataset_originals.csv
        dataset_rows.append({
            "track_id": track_id,
            "path": full_path
        })

        # Save all_original_groups.csv
        groups_rows.append({
            "original_path": full_path,
            "group": "G1"        # all originals
        })

        # Assign obfuscation type (cycle 7 types)
        obf_type = OBF_TYPES[idx % len(OBF_TYPES)]

        selected_obf_rows.append({
            "original_path": full_path,
            "obf_type": obf_type
        })

    # Write CSV files
    pd.DataFrame(dataset_rows).to_csv(OUTPUT_DATASET, index=False)
    pd.DataFrame(groups_rows).to_csv(OUTPUT_GROUPS, index=False)
    pd.DataFrame(selected_obf_rows).to_csv(CSV_SELECTED, index=False)

    print("\n================= SUMMARY =================")
    print(f"dataset_originals.csv : {len(dataset_rows)} rows")
    print(f"all_original_groups.csv : {len(groups_rows)} rows")
    print(f"selected_for_obf.csv : {len(selected_obf_rows)} rows")
    print("===========================================")


if __name__ == "__main__":
    prepare_dataset()
