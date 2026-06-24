import os
import pickle
import pandas as pd
from tqdm import tqdm
import multiprocessing as mp

# =====================================================
# IMPORTS FROM MAIN AUDIO IDENTIFICATION CODE
# =====================================================

# CHANGE THIS LINE IF YOUR MAIN TDA FILE HAS A DIFFERENT NAME
from Audio_ID import load_audio, fingerprint_audio


# =====================================================
# CONFIGURATION
# =====================================================

PAIRS_FILE = "pairs.csv"             # input file from Create_Pairs.py
FP_DIR = "fingerprints_cache"        # directory to store .pkl fingerprints
ERROR_LOG = "fp_errors.log"          # file to store errors

os.makedirs(FP_DIR, exist_ok=True)


# =====================================================
# PATH MAPPING UTILITIES
# =====================================================

def make_fp_path(audio_path: str) -> str:
    """
    Convert an audio file path → safe unique .pkl filename.
    Example:
        deezer_previews_wav/1234.wav
        → fingerprints_cache/deezer_previews_wav__1234.wav.pkl
    """
    abs_path = os.path.abspath(audio_path)
    safe = abs_path.replace(":", "").replace("\\", "__").replace("/", "__")
    return os.path.join(FP_DIR, safe + ".pkl")


def fingerprint_exists(audio_path: str) -> bool:
    """Check if fingerprint already computed."""
    return os.path.exists(make_fp_path(audio_path))


# =====================================================
# WORKER FUNCTION (RUNS IN MULTIPLE CORES)
# =====================================================

def compute_fp(audio_path: str):
    """
    Worker: loads audio → computes fingerprint → saves .pkl
    Returns:
        (audio_path, pkl_path OR None)
    """
    pkl_path = make_fp_path(audio_path)

    # Skip if already computed
    if os.path.exists(pkl_path):
        return audio_path, pkl_path

    try:
        y, sr = load_audio(audio_path)
        fp = fingerprint_audio(y, sr)

        with open(pkl_path, "wb") as f:
            pickle.dump(fp, f, protocol=pickle.HIGHEST_PROTOCOL)

        return audio_path, pkl_path

    except Exception as e:
        # Log error
        with open(ERROR_LOG, "a") as f:
            f.write(f"ERROR processing {audio_path}: {e}\n")

        return audio_path, None


# =====================================================
# MAIN
# =====================================================

def main():
    if not os.path.exists(PAIRS_FILE):
        raise FileNotFoundError(f"{PAIRS_FILE} not found in current directory.")

    # Load all pairs created earlier
    df = pd.read_csv(PAIRS_FILE)

    # UNIQUE audio file paths
    all_files = sorted(set(df["file1"].tolist() + df["file2"].tolist()))

    print(f"\n===================================================")
    print(f" Total unique audio files: {len(all_files)}")
    print(f" Fingerprint cache folder: {os.path.abspath(FP_DIR)}")
    print(f" CPU cores available: {os.cpu_count()}")
    print(f"===================================================\n")

    # Prepare multiprocessing pool
    results = []
    with mp.Pool(processes=os.cpu_count()) as pool:
        for audio_path, pkl_path in tqdm(
            pool.imap_unordered(compute_fp, all_files),
            total=len(all_files),
            desc="Precomputing fingerprints (MULTICORE)"
        ):
            results.append((audio_path, pkl_path))

    # Save the index mapping audio → fingerprint file
    index_df = pd.DataFrame(results, columns=["audio_path", "fp_path"])
    index_df.to_csv(os.path.join(FP_DIR, "fingerprint_index.csv"), index=False)

    print("\n===================================================")
    print(" ✅ FINGERPRINT PRECOMPUTATION COMPLETE")
    print(f" Index saved → {os.path.join(FP_DIR, 'fingerprint_index.csv')}")
    print(f" Errors (if any) → {ERROR_LOG}")
    print("===================================================\n")


if __name__ == "__main__":
    main()
