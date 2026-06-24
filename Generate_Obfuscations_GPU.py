import os
import pandas as pd
from tqdm import tqdm
import random
import torch
import torchaudio

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ORIGINAL_DIR = "deezer_previews_wav"
OBF_ROOT_DIR = "obfuscated_wav"

CSV_ASSIGN = "selected_for_obf.csv"
CSV_MAPPING = "obf_mapping.csv"

# Make output folders
OBF_TYPES = ["pitch", "tempo", "whitenoise", "pinknoise",
             "lowpass", "highpass", "reverb"]

for t in OBF_TYPES:
    os.makedirs(os.path.join(OBF_ROOT_DIR, t), exist_ok=True)

# ============================================================
# LOAD originals from dataset_originals.csv (NEW)
# ============================================================

df_orig = pd.read_csv("dataset_originals.csv")   # path, track_id
all_wavs = df_orig["path"].tolist()

print(f"Loaded {len(all_wavs)} original WAV files.")


# ============================================================
# ASSIGN ONE RANDOM OBFUSCATION TYPE PER SONG
# ============================================================

assign_rows = []
for wav in all_wavs:
    typ = random.choice(OBF_TYPES)
    assign_rows.append({"original_path": wav, "obf_type": typ})

df_assign = pd.DataFrame(assign_rows)
df_assign.to_csv(CSV_ASSIGN, index=False)

print(f"[OK] Assigned 1 obfuscation type per song → {CSV_ASSIGN}")

# ============================================================
# LOAD WAV
# ============================================================

def load_wav(path):
    try:
        audio, sr = torchaudio.load(path)
        return audio.to(DEVICE), sr
    except:
        return None, None


# ============================================================
# TEMPO (WINDOWS SAFE GPU VERSION)
# ============================================================

def obf_tempo(audio, sr, rate=0.85):
    n_fft = 2048
    hop = 512
    win = torch.hann_window(n_fft).to(DEVICE)

    stft = torch.stft(
        audio,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=win,
        return_complex=True
    )

    time_steps = torch.arange(0, stft.size(-1), rate, device=DEVICE)
    time_steps = time_steps.long().clamp(max=stft.size(-1) - 1)

    stretched = stft[..., time_steps]

    istft = torch.istft(
        stretched,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=win,
        length=int(audio.size(1) / rate)
    )

    if istft.dim() == 1:
        istft = istft.unsqueeze(0)
    return istft


# ============================================================
# PITCH SHIFT (GPU)
# ============================================================

def obf_pitch(audio, sr, semitones=2):
    factor = 2 ** (semitones / 12)
    new_sr = int(sr * factor)
    return torchaudio.functional.resample(
        torchaudio.functional.resample(audio, sr, new_sr),
        new_sr, sr
    )


# ============================================================
# OTHER GPU EFFECTS
# ============================================================

def obf_whitenoise(audio, sr, noise_db=-20):
    noise = torch.randn_like(audio, device=DEVICE)
    return audio + noise * (10 ** (noise_db / 20))

def obf_lowpass(audio, sr, cutoff=3000):
    return torchaudio.functional.lowpass_biquad(audio, sr, cutoff)

def obf_highpass(audio, sr, cutoff=3000):
    return torchaudio.functional.highpass_biquad(audio, sr, cutoff)

def obf_reverb(audio, sr):
    ch = audio.size(0)
    ir = torch.randn(ch, 1, int(0.25 * sr), device=DEVICE)
    ir = ir / ir.abs().max()

    audio = audio.unsqueeze(0)
    ir = ir.repeat(1, ch, 1)
    out = torch.nn.functional.conv1d(audio, ir)
    return out.squeeze(0)

def obf_pinknoise(audio, sr, noise_db=-25):
    N = audio.shape[1]
    freqs = torch.fft.rfft(audio, dim=1)
    scale = 1 / torch.sqrt(torch.arange(1, freqs.size(1) + 1, device=DEVICE))
    pink = torch.fft.irfft(freqs * scale, n=N, dim=1)
    return audio + pink * (10 ** (noise_db / 20))


# ============================================================
# OBF MAP
# ============================================================

OBF_GPU_MAP = {
    "pitch": obf_pitch,
    "tempo": obf_tempo,
    "whitenoise": obf_whitenoise,
    "lowpass": obf_lowpass,
    "highpass": obf_highpass,
    "reverb": obf_reverb,
    "pinknoise": obf_pinknoise
}


# ============================================================
# MAIN LOOP
# ============================================================

df = df_assign
print(f"Loaded {len(df)} tasks. Using device: {DEVICE}")

mapping_rows = []

for idx, row in tqdm(df.iterrows(), total=len(df), desc="GPU Obfuscating"):
    orig = row["original_path"]
    typ = row["obf_type"]

    name = os.path.basename(orig).replace(".wav", "")
    out_path = os.path.join(OBF_ROOT_DIR, typ, f"{name}__{typ}.wav")

    if os.path.exists(out_path):
        mapping_rows.append({"original": orig, "obf": out_path, "type": typ})
        continue

    audio, sr = load_wav(orig)
    if audio is None:
        print("Error reading", orig)
        continue

    try:
        fn = OBF_GPU_MAP[typ]
        out_audio = fn(audio, sr)
        torchaudio.save(out_path, out_audio.cpu(), sr)
    except Exception as e:
        print(f"Error applying {typ} to {orig}: {e}")
        continue

    mapping_rows.append({"original": orig, "obf": out_path, "type": typ})

pd.DataFrame(mapping_rows).to_csv(CSV_MAPPING, index=False)

print("\n==============================")
print("🎉 GPU OBFUSCATION COMPLETE (WINDOWS SAFE)")
print(f"Generated: {len(mapping_rows)} files")
print("==============================")
