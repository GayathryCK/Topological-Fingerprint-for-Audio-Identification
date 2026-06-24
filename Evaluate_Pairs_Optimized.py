import os
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
from multiprocessing import Pool, cpu_count

# CHANGE "Audio_ID" if your main TDA file has a different name
from Audio_ID import (
    compare_fingerprints,
    get_matrix_from_dict,
    get_delta_t_matching,
    get_error_from_matching,
)

# ============================================================
# CONFIG
# ============================================================

PAIRS_FILE = "pairs.csv"
FP_DIR = "fingerprints_cache"

RESULTS_FILE = "eval_pair_results.csv"
THRESHOLD_FILE = "eval_threshold.txt"
METRICS_FILE = "eval_metrics_summary.txt"
CONFUSION_FILE = "eval_confusion_matrix.txt"
ROC_CSV = "eval_roc_curve.csv"
PR_CSV = "eval_pr_curve.csv"
POS_ERR_CSV = "eval_positive_errors.csv"
NEG_ERR_CSV = "eval_negative_errors.csv"
PER_OBF_CSV = "eval_per_obfuscation_metrics.csv"

LAMBDA_VALUE = 0.3
FPR_TARGET = 0.01   # target false positive rate for threshold


# ============================================================
# FINGERPRINT LOADING
# ============================================================

def make_fp_path(audio_path: str) -> str:
    abs_path = os.path.abspath(audio_path)
    safe = abs_path.replace(":", "").replace("\\", "__").replace("/", "__")
    return os.path.join(FP_DIR, safe + ".pkl")


def load_fingerprint(audio_path: str):
    fp_path = make_fp_path(audio_path)
    if not os.path.exists(fp_path):
        raise FileNotFoundError(f"Fingerprint missing for {audio_path}")
    with open(fp_path, "rb") as f:
        return pickle.load(f)


# ============================================================
# ERROR FROM PRECOMPUTED FINGERPRINTS
# ============================================================

def error_from_fingerprints(fp1, fp2, lambda_value=0.3):
    distances_dict = compare_fingerprints(fp1, fp2)
    distances, keys_1, keys_2 = get_matrix_from_dict(distances_dict, fp1, fp2)
    d = {"distances": distances, "keys_1": keys_1, "keys_2": keys_2}

    weights = np.array([lambda_value, 1.0 - lambda_value])
    matching_delta_t = get_delta_t_matching(d, dimensions_weight=weights)
    return get_error_from_matching(matching_delta_t)


# ============================================================
# OBFUSCATION TYPE INFERENCE
# ============================================================

def infer_obf_type(f1, f2):
    def _get(path):
        path = path.replace("\\", "/")
        parts = path.split("/")
        if "obfuscated_wav" in parts:
            idx = parts.index("obfuscated_wav")
            if idx + 1 < len(parts):
                return parts[idx + 1]
        return None

    t1 = _get(f1)
    t2 = _get(f2)
    if t1 is None and t2 is None:
        return "none"
    return t1 or t2 or "unknown"


# ============================================================
# PARALLEL EVALUATION WORKER
# ============================================================

def eval_one_pair(row):
    file1, file2, label = row
    file1, file2 = str(file1), str(file2)
    label = int(label)

    obf_type = infer_obf_type(file1, file2)

    try:
        fp1 = load_fingerprint(file1)
        fp2 = load_fingerprint(file2)
        err = error_from_fingerprints(fp1, fp2, lambda_value=LAMBDA_VALUE)
    except Exception as e:
        print(f"[ERROR] {file1} vs {file2}: {e}")
        err = np.nan

    return (file1, file2, label, err, obf_type)


# ============================================================
# MULTI-CORE PARALLEL EXECUTION
# ============================================================

def compute_pair_errors_parallel():
    if not os.path.exists(PAIRS_FILE):
        raise FileNotFoundError(f"{PAIRS_FILE} missing")

    df = pd.read_csv(PAIRS_FILE)
    print(f"Loaded {len(df)} pairs.")

    rows = list(zip(df["file1"], df["file2"], df["label"]))

    n_workers = max(1, cpu_count() - 1)
    print(f"Using {n_workers} CPU cores.")

    results = []
    with Pool(n_workers) as pool:
        for out in tqdm(pool.imap(eval_one_pair, rows), total=len(rows), desc="Evaluating pairs"):
            results.append(out)

    res_df = pd.DataFrame(results, columns=["file1", "file2", "label", "error", "obf_type"])
    res_df.to_csv(RESULTS_FILE, index=False)
    print(f"Saved → {RESULTS_FILE}")

    return res_df


# ============================================================
# THRESHOLD LEARNING
# ============================================================

def learn_threshold(res_df):
    valid = res_df.dropna(subset=["error"])
    neg = valid.loc[valid["label"] == 0, "error"].values
    pos = valid.loc[valid["label"] == 1, "error"].values

    pd.DataFrame({"pos": pos}).to_csv(POS_ERR_CSV, index=False)
    pd.DataFrame({"neg": neg}).to_csv(NEG_ERR_CSV, index=False)

    if len(neg) == 0:
        raise RuntimeError("No negative samples, cannot train threshold.")

    neg_sorted = np.sort(neg)
    N = len(neg_sorted)

    idx = int(FPR_TARGET * N)
    idx = max(0, min(idx, N - 1))

    kappa = neg_sorted[idx]

    with open(THRESHOLD_FILE, "w") as f:
        f.write(str(kappa))

    print("\n========================================")
    print(" Learned threshold (κ_top)")
    print("========================================")
    print(f"Negatives : {N}")
    print(f"Target FPR: {FPR_TARGET}")
    print(f"κ_top     : {kappa:.6f}")
    print("========================================\n")

    return kappa, pos, neg


# ============================================================
# METRICS
# ============================================================

def compute_classification_metrics(y_true, errors, threshold):
    y_pred = (errors < threshold).astype(int)

    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    acc = (tp + tn) / len(y_true)
    prec = tp / (tp + fp + 1e-9)
    rec = tp / (tp + fn + 1e-9)
    f1 = 2 * prec * rec / (prec + rec + 1e-9)

    return tp, tn, fp, fn, acc, prec, rec, f1, y_pred


def print_and_save_metrics(tp, tn, fp, fn, acc, prec, rec, f1):
    print("=====================================")
    print(" FINAL CLASSIFICATION METRICS")
    print("=====================================")
    print(f"TP: {tp}  TN: {tn}  FP: {fp}  FN: {fn}")
    print("-------------------------------------")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print("=====================================")

    with open(METRICS_FILE, "w") as f:
        f.write(f"TP {tp}\nTN {tn}\nFP {fp}\nFN {fn}\n")
        f.write(f"Accuracy {acc:.4f}\nPrecision {prec:.4f}\nRecall {rec:.4f}\nF1 {f1:.4f}\n")

    with open(CONFUSION_FILE, "w") as f:
        f.write(f"{tp},{tn},{fp},{fn}\n")


# ============================================================
# ROC + PR + HISTOGRAMS + PER-OBFUSCATION
# ============================================================

def compute_roc_pr_curves(y_true, errors):
    order = np.argsort(errors)
    errors = errors[order]
    y = y_true[order]

    thresholds = np.unique(errors)

    fpr_list, tpr_list = [], []
    prec_list, rec_list = [], []

    P = np.sum(y_true == 1)
    N = np.sum(y_true == 0)

    for thr in thresholds:
        y_pred = (errors < thr).astype(int)

        tp = np.sum((y == 1) & (y_pred == 1))
        fp = np.sum((y == 0) & (y_pred == 1))
        fn = np.sum((y == 1) & (y_pred == 0))

        tpr = tp / P if P > 0 else 0
        fpr = fp / N if N > 0 else 0
        prec = tp / (tp + fp + 1e-9)
        rec = tp / (tp + fn + 1e-9)

        fpr_list.append(fpr)
        tpr_list.append(tpr)
        prec_list.append(prec)
        rec_list.append(rec)

    pd.DataFrame({"threshold": thresholds, "fpr": fpr_list, "tpr": tpr_list}).to_csv(ROC_CSV, index=False)
    pd.DataFrame({"threshold": thresholds, "precision": prec_list, "recall": rec_list}).to_csv(PR_CSV, index=False)

    # ROC plot
    plt.figure(figsize=(5, 5))
    plt.plot(fpr_list, tpr_list)
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve")
    plt.tight_layout()
    plt.savefig("eval_roc_curve.png")
    plt.close()

    # PR plot
    plt.figure(figsize=(5, 5))
    plt.plot(rec_list, prec_list)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("PR Curve")
    plt.tight_layout()
    plt.savefig("eval_pr_curve.png")
    plt.close()


def plot_error_distributions(pos_errors, neg_errors):
    plt.figure(figsize=(6, 4))
    plt.hist(pos_errors, bins=40)
    plt.tight_layout()
    plt.savefig("eval_positive_error_hist.png")
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.hist(neg_errors, bins=40)
    plt.tight_layout()
    plt.savefig("eval_negative_error_hist.png")
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.hist(pos_errors, bins=40, alpha=0.6, label="pos")
    plt.hist(neg_errors, bins=40, alpha=0.6, label="neg")
    plt.legend()
    plt.tight_layout()
    plt.savefig("eval_overlaid_error_hist.png")
    plt.close()


def per_obfuscation_metrics(res_df, y_pred):
    valid = res_df.dropna(subset=["error"]).copy()
    valid["pred"] = y_pred

    rows = []
    for obf_type, grp in valid.groupby("obf_type"):
        y_true = grp["label"].astype(int).values
        y_hat = grp["pred"].astype(int).values

        tp = np.sum((y_true == 1) & (y_hat == 1))
        tn = np.sum((y_true == 0) & (y_hat == 0))
        fp = np.sum((y_true == 0) & (y_hat == 1))
        fn = np.sum((y_true == 1) & (y_hat == 0))

        acc = (tp + tn) / len(y_true)
        prec = tp / (tp + fp + 1e-9)
        rec = tp / (tp + fn + 1e-9)
        f1 = 2 * prec * rec / (prec + rec + 1e-9)

        rows.append({
            "obf_type": obf_type,
            "n_pairs": len(y_true),
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1
        })

    pd.DataFrame(rows).to_csv(PER_OBF_CSV, index=False)


# ============================================================
# MAIN
# ============================================================

def main():
    # 1) Evaluate all pairs (MULTI-CORE)
    res_df = compute_pair_errors_parallel()

    # 2) Learn threshold
    kappa_top, pos_errors, neg_errors = learn_threshold(res_df)

    # 3) Compute metrics at this threshold
    valid = res_df.dropna(subset=["error"])
    y_true = valid["label"].astype(int).values
    errors = valid["error"].astype(float).values

    tp, tn, fp, fn, acc, prec, rec, f1, y_pred = compute_classification_metrics(
        y_true, errors, kappa_top
    )
    print_and_save_metrics(tp, tn, fp, fn, acc, prec, rec, f1)

    # 4) ROC + PR
    compute_roc_pr_curves(y_true, errors)

    # 5) Histograms
    plot_error_distributions(pos_errors, neg_errors)

    # 6) Per-obfuscation breakdown
    per_obfuscation_metrics(res_df, y_pred)

    print("\n🎉 Advanced optimized evaluation complete.\n")


if __name__ == "__main__":
    main()
