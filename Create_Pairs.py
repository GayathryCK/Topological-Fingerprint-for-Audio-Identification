import os
import random
import pandas as pd
from tqdm import tqdm

# ============================================================
# CONFIG
# ============================================================

OBF_MAPPING_FILE = "obf_mapping.csv"
ORIGINALS_FILE = "dataset_originals.csv"   # NEW (no groups needed)

OUTPUT_PAIRS = "pairs.csv"
random.seed(42)

# ============================================================
# LOAD CSV DATA
# ============================================================

df_map = pd.read_csv(OBF_MAPPING_FILE)
df_groups = pd.read_csv(ORIGINALS_FILE)

# Dictionary: original -> obf
obf_dict = {row["original"]: row["obf"] for _, row in df_map.iterrows()}

all_originals = list(obf_dict.keys())    # 6974 originals
all_obfs = list(obf_dict.values())       # 6974 obfuscated

N = len(all_originals)
print(f"Loaded {N} originals and {N} obfuscated.")

# ============================================================
# POSITIVE PAIRS
# ============================================================

positive_pairs = [
    {"file1": orig, "file2": obf_dict[orig], "label": 1}
    for orig in all_originals
]

print(f"Positive pairs: {len(positive_pairs)}")


# ============================================================
# NEGATIVE PAIRS (same-size as positive)
# ============================================================

NEG_TOTAL = len(positive_pairs)          # 6974
NEG_HALF = NEG_TOTAL // 2                # 3487

negative_pairs = []

# ------------------------------------------------------------
# NEG TYPE A: original_i vs original_j (j ≠ i)
# ------------------------------------------------------------

for _ in tqdm(range(NEG_HALF), desc="Negative A (orig vs orig)"):
    f1 = random.choice(all_originals)
    f2 = random.choice(all_originals)

    while f1 == f2:
        f2 = random.choice(all_originals)

    negative_pairs.append({
        "file1": f1,
        "file2": f2,
        "label": 0
    })

# ------------------------------------------------------------
# NEG TYPE B: original_i vs WRONG obf (k ≠ i)
# ------------------------------------------------------------

for _ in tqdm(range(NEG_HALF), desc="Negative B (orig vs wrong obf)"):
    f1 = random.choice(all_originals)
    wrong_obf = random.choice(all_obfs)

    # ensure NOT matching pair
    while obf_dict[f1] == wrong_obf:
        wrong_obf = random.choice(all_obfs)

    negative_pairs.append({
        "file1": f1,
        "file2": wrong_obf,
        "label": 0
    })


print(f"Negative pairs: {len(negative_pairs)}")

# ============================================================
# SAVE PAIRS
# ============================================================

df_pairs = pd.DataFrame(positive_pairs + negative_pairs)
df_pairs.to_csv(OUTPUT_PAIRS, index=False)

print("\n======================================")
print("🎉 PAIRS CREATED SUCCESSFULLY")
print(f"Total pairs saved: {len(df_pairs)}")
print(f"Saved → {OUTPUT_PAIRS}")
print("======================================")
