# Topological Audio Analysis

#Import Packages

import librosa as lb
import soundfile as sf
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from itertools import product
import warnings
import subprocess
import gudhi
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr
from scipy.ndimage import median_filter
from collections import OrderedDict
from functools import partial
from itertools import product

from sox import Transformer, Combiner


# Default parameters

DEFAULT_SR = 44100
DEFAULT_MONO = True
DEFAULT_FFT = 2048
WINDOW_SIZE = 1024
HOP_LENGTH = 256
NB_BINS = 128
F_MIN, F_MAX = 1, None

WINDOWS_OVERLAP = 0.4    # time overlap
WINDOW_LENGTH = 1.0      # seconds
WINDOW_HEIGHT = 30       # mel bins
WINDOWS_HEIGHT_OVERLAP = 0.2  # vertical overlap in mel bins

#Load learned threshold (κ_top)

def load_learned_threshold(path="eval_threshold.txt", default=5.0):
    """
    Load threshold from evaluation pipeline.
    Falls back to default if file missing.
    """
    try:
        with open(path, "r") as f:
            val = float(f.read().strip())
        print(f"[INFO] Loaded κ_top from '{path}': {val:.6f}")
        return val
    except Exception as e:
        print(f"[WARN] Could not load learned threshold ({e}). Using default = {default}")
        return default

# Audio track functions

def load_audio(file_path, sr=DEFAULT_SR, mono=True):
    """
    Load an audio file and return (samples, sample_rate).
    """
    y, sr = lb.load(file_path, sr=sr, mono=mono)
    return y, sr


def extract_clip(y, sr, t_start, t_end):
    """
    Extract a time interval [t_start, t_end] (in seconds) from audio samples.
    """
    assert t_start < t_end, "t_start must be smaller than t_end"
    s0 = int(t_start * sr)
    s1 = int(t_end * sr)
    s1 = min(s1, len(y))
    return y[s0:s1]


def save_audio(file_path, y, sr):
    """
    Save samples to an audio file.
    """
    sf.write(file_path, y, sr)
    return True

# Spectrogram functions

def compute_stft(y, sr):
    """Compute Short-Time Fourier Transform."""
    spec = lb.stft(y=y, n_fft=WINDOW_SIZE, hop_length=HOP_LENGTH, window="hann", center=True)
    return spec, sr


def compute_mel_spectrogram(y, sr):
    """Compute Mel-spectrogram from raw waveform."""
    params = {
        "sr": sr,
        "hop_length": HOP_LENGTH,
        "n_fft": WINDOW_SIZE,
        "fmin": F_MIN,
        "fmax": F_MAX or sr / 2,
        "n_mels": NB_BINS,
    }
    spec = lb.feature.melspectrogram(y=y, **params)
    return spec, sr


def amplitude_to_db(spec):
    """Convert amplitude to decibels."""
    spec_db = lb.amplitude_to_db(np.abs(spec), ref=np.max)
    return np.nan_to_num(spec_db, nan=0.0, posinf=0.0, neginf=0.0)


def normalize(spec_db):
    """Normalize spectrogram to 0–1 range."""
    m = np.max(spec_db) - np.min(spec_db)
    if m == 0:
        return np.zeros_like(spec_db)
    return (spec_db - np.min(spec_db)) / m


def pixel_to_time(p, sr, hop_length=HOP_LENGTH, n_fft=WINDOW_SIZE, offset=0):
    """Convert spectrogram column index to time (s)."""
    return (n_fft / 2 + hop_length * p) / sr + offset


def time_to_pixel(t, sr, hop_length=HOP_LENGTH, n_fft=WINDOW_SIZE, offset=0):
    """Convert time (s) to spectrogram column index."""
    return int(max(0, ((t - offset) * sr - n_fft / 2) / hop_length))


def pixel_to_frequency(p, sr, n_fft=WINDOW_SIZE, fmin=F_MIN, fmax=F_MAX, mel=False):
    """Convert pixel index to frequency value."""
    if mel:
        freqs = lb.mel_frequencies(n_mels=NB_BINS, fmin=fmin, fmax=fmax or sr / 2)
    else:
        freqs = lb.fft_frequencies(sr=sr, n_fft=n_fft)
    return freqs[p]


def frequency_to_pixel(f, sr, n_fft=WINDOW_SIZE, fmin=F_MIN, fmax=F_MAX, mel=False):
    """Convert frequency value to pixel index."""
    if mel:
        freqs = lb.mel_frequencies(n_mels=NB_BINS, fmin=fmin, fmax=fmax or sr / 2)
    else:
        freqs = lb.fft_frequencies(sr=sr, n_fft=n_fft)
    if f > freqs[-1]:
        return len(freqs) - 1
    return int(np.argmax(freqs >= f))


def time_to_frame(t, sr, hop_length):
    """Convert time (s) to frame index."""
    return int(t * sr / hop_length)

def frame_times(n_frames, sr, hop_length):
    """Return array of frame center times for each frame."""
    return np.arange(n_frames) * hop_length / sr

# Plotting functions: waveform, spectrograms

def plot_waveform(y, sr, title="Waveform"):
    plt.figure(figsize=(10, 3))
    lb.display.waveshow(y, sr=sr, alpha=0.7)
    plt.title(title)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.show()


def plot_spectrograms(y, sr, label="Track"):
    print(f"Plotting STFT Spectrogram - {label}")
    stft, _ = compute_stft(y, sr)
    stft_db = amplitude_to_db(stft)
    plt.figure(figsize=(10, 4))
    lb.display.specshow(
        stft_db,
        sr=sr,
        hop_length=HOP_LENGTH,
        x_axis="time",
        y_axis="log",
        cmap="magma",
    )
    plt.colorbar(format="%+2.0f dB")
    plt.title(f"STFT Spectrogram - {label}")
    plt.tight_layout()
    plt.show()

    print(f"Plotting Mel Spectrogram - {label}")
    mel, _ = compute_mel_spectrogram(y, sr)
    mel_db = amplitude_to_db(mel)
    plt.figure(figsize=(10, 4))
    lb.display.specshow(
        mel_db,
        sr=sr,
        hop_length=HOP_LENGTH,
        x_axis="time",
        y_axis="mel",
        cmap="magma",
    )
    plt.colorbar(format="%+2.0f dB")
    plt.title(f"Mel Spectrogram - {label}")
    plt.tight_layout()
    plt.show()

# Persistent homology (Gudhi)

def build_cubical_complex_from_image(image, super_level=True):
    """
    Build a 2D cubical complex from an image for PH.
    """
    img = np.array(image, dtype=float)

    # For super-level filtrations we invert the values
    filt_img = -img if super_level else img

    # Expand each pixel into 2x2 to match Gudhi's top-cell representation
    v = np.repeat(np.repeat(filt_img, 2, axis=0), 2, axis=1)

    # Dimensions of the cubical complex (same formula as original code)
    dims = [2 * (s - 1) + 1 for s in img.shape]

    # Edge maxima horizontally and vertically
    horiz = np.maximum(v[:, :-1], v[:, 1:])
    vert = np.maximum(v[:-1, :], v[1:, :])

    # Center values from neighbouring edges
    center = np.maximum(
        np.maximum(horiz[:-1, :], horiz[1:, :]),
        np.maximum(vert[:, :-1], vert[:, 1:])
    )

    # Gudhi expects the top cells in row-major (transposed then flattened)
    cube = gudhi.CubicalComplex(
        dimensions=dims,
        top_dimensional_cells=center.T.ravel()
    )

    # Compute persistence once and store it inside
    cube.persistence(homology_coeff_field=2, min_persistence=0.0)

    return {"complex": cube, "super_level": super_level}


def compute_ph_super_level(image):
    """Compute persistent homology for a super-level filtration."""
    return build_cubical_complex_from_image(image, super_level=True)


def compute_ph_sub_level(image):
    """Compute persistent homology for a sub-level filtration."""
    return build_cubical_complex_from_image(image, super_level=False)


def get_persistence_diagram(ph_obj, dimension, reduce=True):
    """
    Extract persistence diagram for a given homology dimension.
    """
    intervals = np.array(
        ph_obj["complex"].persistence_intervals_in_dimension(dimension)
    )

    # For super-level filtrations we flipped once at input,
    # so we flip back here to recover the original birth/death values.
    if ph_obj["super_level"]:
        intervals = -intervals

    # In H0 there is usually one "infinite" component; often removed
    if reduce and dimension == 0 and intervals.shape[0] > 0:
        intervals = intervals[:-1]

    return intervals

# Betti Curves

def compute_betti_curve(pd, is_super_level=True):
    """
    Convert a persistence diagram (birth, death) array to a Betti curve (x, y).
    """
    # Handle empty or degenerate diagrams
    if pd is None or len(pd.shape) < 2 or pd.shape[0] == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 0.0])

    births, deaths = pd[:, 0], pd[:, 1]

    # Orientation consistency: births < deaths for sub-level, > for super-level
    assert (np.all(births < deaths) and not is_super_level) or \
           (np.all(births > deaths) and is_super_level), "Invalid birth/death ordering."

    births_v = np.ones_like(births)
    deaths_v = -np.ones_like(deaths)

    all_coords = np.concatenate([births, deaths])
    all_vals = np.concatenate([births_v, deaths_v])

    order = np.argsort(all_coords)
    if is_super_level:
        order = np.flip(order)

    x = all_coords[order]
    v = all_vals[order]
    y = np.cumsum(v)

    # Do NOT normalize or rescale: keep raw filtration values
    return x, y


def betti_over_coordinates(xy_list, sorted_coordinates, is_super_level=True):
    """
    Interpolate several Betti curves on a common coordinate grid.
    """
    assert np.all(sorted_coordinates[1:] >= sorted_coordinates[:-1])

    def interp_fct(x_old, y_old):
        try:
            interp_y = interp1d(
                x_old,
                y_old,
                fill_value=0.0,
                kind="next" if is_super_level else "previous",
                bounds_error=False,
            )(sorted_coordinates)
        except ValueError:
            interp_y = np.zeros_like(sorted_coordinates)
        return (sorted_coordinates, interp_y)

    return [interp_fct(x, y) for (x, y) in xy_list]


def betti_same_coordinates(xy_list, is_super_level=True):
    """
    Align multiple Betti curves on a shared coordinate grid.
    """
    all_x = np.concatenate([np.ravel(x) for (x, _) in xy_list])
    sorted_coords = np.sort(np.unique(all_x))
    return betti_over_coordinates(xy_list, sorted_coords, is_super_level=is_super_level)


def betti_distance(pd1, pd2, is_super_level=True):
    """
    Compute L1 distance between two Betti curves.
    Accepts either persistence diagrams (birth-death arrays)
    or already computed (x, y) Betti curve tuples.
    """
    # If already (x, y) pairs, skip recomputation
    if isinstance(pd1, tuple) and isinstance(pd2, tuple):
        x1, y1 = pd1
        x2, y2 = pd2
    else:
        x1, y1 = compute_betti_curve(pd1, is_super_level=is_super_level)
        x2, y2 = compute_betti_curve(pd2, is_super_level=is_super_level)

    (coords, y1_aligned), (_, y2_aligned) = betti_same_coordinates(
        [(x1, y1), (x2, y2)], is_super_level=is_super_level
    )

    if is_super_level:
        v1, v2 = y1_aligned[1:], y2_aligned[1:]
    else:
        v1, v2 = y1_aligned[:-1], y2_aligned[:-1]

    diff = np.abs(v1 - v2)
    return np.sum(np.diff(coords) * diff)


def plot_betti_curve(x0, y0, x1=None, y1=None, label_prefix="Track"):
    """
    Plot Betti curves (β0, β1) with original scaling (no normalization).
    """
    plt.figure(figsize=(8, 4))
    plt.semilogy(x0, y0, "-", label=f"{label_prefix} β0")
    if x1 is not None and y1 is not None:
        plt.semilogy(x1, y1, "-", label=f"{label_prefix} β1")
    plt.xlabel("Filtration value")
    plt.ylabel("Betti number (log scale)")
    plt.legend()
    plt.tight_layout()
    plt.show()

# Betti Curve Approximation (Fixed Grid Resampling)

def approximate_betti_curve(pd, is_super_level=True, coordinates=None):
    """
    Resample a Betti curve on a fixed coordinate grid.
    Used for BettiCurveApproximation.vectorize().
    """
    # Compute the exact Betti curve first
    x, y = compute_betti_curve(pd, is_super_level=is_super_level)

    # Default coordinate grid (if not provided)
    if coordinates is None:
        # The researcher used a simple uniform grid over [min(x), max(x)]
        coordinates = np.linspace(np.min(x), np.max(x), 200)

    # Interpolate onto the fixed grid
    aligned = betti_over_coordinates([(x, y)], coordinates, is_super_level=is_super_level)
    return aligned[0]  # returns (x_resampled, y_resampled)


def betti_distance_over_coordinates(pd1, pd2, coordinates, is_super_level=True):
    """
    Compute L1 distance between two Betti curves using fixed coordinates.
    Equivalent to BettiCurveApproximation.distance().
    """
    # Align both curves to the provided fixed grid
    (x1, y1) = betti_over_coordinates([pd1], coordinates, is_super_level=is_super_level)[0]
    (x2, y2) = betti_over_coordinates([pd2], coordinates, is_super_level=is_super_level)[0]

    # Truncate edges like original distance()
    if is_super_level:
        y1, y2 = y1[1:], y2[1:]
    else:
        y1, y2 = y1[:-1], y2[:-1]

    diff = np.abs(y1 - y2)
    return np.sum(np.diff(coordinates) * diff)

def compute_betti_curves_from_track(y, sr, label_prefix="Track"):
    """
    Compute and plot Betti curves (β0, β1) together for the first spectrogram window of a track.
    """
    windows = get_windows_from_audio(y, sr)
    if len(windows) == 0:
        print("No windows found for Betti curve computation.")
        return

    # Use first window only (for consistency with research baseline)
    first_window = list(windows.values())[0]
    ph_obj = compute_ph_super_level(first_window)

    betti_curves = {}
    for dim in [0, 1]:
        pd = get_persistence_diagram(ph_obj, dim)
        x, y_curve = compute_betti_curve(pd, is_super_level=True)
        betti_curves[dim] = (x, y_curve)

    # Plot both β0 and β1 together in the same figure
    plt.figure(figsize=(8, 4))
    plt.semilogy(
        betti_curves[0][0], betti_curves[0][1],
        "-", label=f"{label_prefix} β0"
    )
    plt.semilogy(
        betti_curves[1][0], betti_curves[1][1],
        "-", label=f"{label_prefix} β1"
    )
    plt.xlabel("Filtration value")
    plt.ylabel("Betti number (log scale)")
    plt.legend()
    plt.title(f"Betti Curves - {label_prefix}")
    plt.tight_layout()
    plt.show()

# Pipeline: Windowing, Fingerprinting, and Comparison

# tqdm fallback
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, *args, **kwargs): return x


def map_windows(windows, func):
    """Apply a function to each window."""
    return OrderedDict([(k, func(w)) for k, w in windows.items()])


def map2_windows(windowsA, windowsB, func):
    """Apply a binary function to all window pairs between two sets."""
    return OrderedDict(
        [((k1, k2), func(w1, w2))
         for (k1, w1), (k2, w2) in product(windowsA.items(), windowsB.items())]
    )


def map2_by_freq(subA, subB, func):
    """Apply comparison by frequency-band category."""
    categories = sorted(set([key[2] for key in subA]))
    results = {}
    for cat in categories:
        def _filter(x):
            return {(k[0], k[1]): s for k, s in x.items() if k[2] == cat}
        results[cat] = map2_windows(_filter(subA), _filter(subB), func)
    return results


def get_windows_from_audio(y, sr):
    """
    Split a Mel-spectrogram into overlapping time windows.
    """
    spec, _ = compute_mel_spectrogram(y, sr)
    total_time = pixel_to_time(spec.shape[1], sr)
    starts = np.arange(0, total_time, WINDOW_LENGTH * (1 - WINDOWS_OVERLAP))
    ends = np.array([s + WINDOW_LENGTH for s in starts])

    windows = OrderedDict()
    for s, e in zip(starts, ends):
        start_px, end_px = time_to_pixel(s, sr), time_to_pixel(e, sr)
        clip = spec[:, start_px:end_px]
        windows[(s, e)] = normalize(amplitude_to_db(clip))
    return windows


def get_subimages_from_audio(y, sr):
    """
    Split spectrogram into overlapping time-frequency subimages.
    """
    spec, _ = compute_mel_spectrogram(y, sr)
    total_time = pixel_to_time(spec.shape[1], sr)
    starts = np.arange(0, total_time, WINDOW_LENGTH * (1 - WINDOWS_OVERLAP))
    ends = np.array([s + WINDOW_LENGTH for s in starts])

    subimages = OrderedDict()
    freq_starts = np.arange(0, spec.shape[0],
                            int(WINDOW_HEIGHT * (1 - WINDOWS_HEIGHT_OVERLAP)))

    for s, e in zip(starts, ends):
        start_px, end_px = time_to_pixel(s, sr), time_to_pixel(e, sr)
        for fc1 in freq_starts:
            patch = spec[fc1:fc1 + WINDOW_HEIGHT, start_px:end_px]
            subimages[(s, e, fc1)] = normalize(amplitude_to_db(patch))
    return subimages


def windows_to_ph(windows, compute_ph_fct):
    """
    Apply PH computation to each window.
    """
    fct = lambda img: compute_ph_fct(img)
    return map_windows(windows, fct)


def ph_to_vectors(pd_windows, is_super_level=True):
    """
    Convert each window's persistence diagram to Betti vectors.
    """
    results = {}
    for d in [0, 1]:
        diag = get_persistence_diagram(pd_windows, d)
        results[d] = compute_betti_curve(diag, is_super_level=is_super_level)
    return results


def window_to_ph_vector(window, compute_ph_fct, is_super_level=True):
    """
    One window -> PH -> Betti curves (dim 0 and 1)
    """
    ph_obj = compute_ph_fct(window)
    out = {}
    for d in [0, 1]:
        diag = get_persistence_diagram(ph_obj, d)
        out[d] = compute_betti_curve(diag, is_super_level=is_super_level)
    return out


def fingerprint_audio(y, sr):
    """
    Build a fingerprint (Betti curves) for each time window.
    """
    windows = get_windows_from_audio(y, sr)
    return map_windows(windows,
                       lambda w: window_to_ph_vector(w, compute_ph_super_level))


def fingerprint_audio_subimages(y, sr):
    """
    Build fingerprint for subimage bands (time + frequency blocks).
    """
    sub = get_subimages_from_audio(y, sr)
    return map_windows(sub,
                       lambda w: window_to_ph_vector(w, compute_ph_super_level))


def compare_fingerprints(fa, fb):
    """
    Compare two audio fingerprints (window-by-window).
    """
    return map2_windows(
        fa, fb,
        lambda w1, w2: {d: betti_distance(w1[d], w2[d])
                        for d in [0, 1]}
    )


def compare_fingerprints_subimages(fa, fb):
    """
    Compare subimage fingerprints by frequency category.
    """
    return map2_by_freq(
        fa, fb,
        lambda w1, w2: {d: betti_distance(w1[d], w2[d])
                        for d in [0, 1]}
    )


def compare_audios(y1, sr1, y2, sr2):
    """
    Compare two full audio clips using Betti-curve fingerprints.
    """
    f1 = fingerprint_audio(y1, sr1)
    f2 = fingerprint_audio(y2, sr2)
    return compare_fingerprints(f1, f2)


def compare_audios_subimages(y1, sr1, y2, sr2):
    """
    Compare two audios by their subimage fingerprints.
    """
    f1 = fingerprint_audio_subimages(y1, sr1)
    f2 = fingerprint_audio_subimages(y2, sr2)
    return compare_fingerprints_subimages(f1, f2)


def get_matrix_from_dict(distances, fp1, fp2):
    """
    Convert nested fingerprint distances into matrix + key lists.
    """
    m = [[[distances[(k, k2)][d] for d in [0, 1]] for k2 in fp2]
         for k in fp1]
    keys_1, keys_2 = list(fp1.keys()), list(fp2.keys())
    return m, keys_1, keys_2


# Matching and Error Metrics

def get_delta_t_matching(dist_dict, dimensions_weight=np.array([1.0, 0.0])):
    """
    Perform Hungarian matching to find temporal alignment between two tracks.
    """
    distances = np.array(dist_dict["distances"])
    d = np.dot(distances, dimensions_weight)

    ind_min0, ind_min1 = linear_sum_assignment(d)
    keys_1 = dist_dict["keys_1"]
    keys_2 = dist_dict["keys_2"]

    min_keys_1 = np.array([np.mean(keys_1[i]) for i in ind_min0])
    min_keys_2 = np.array([np.mean(keys_2[j]) for j in ind_min1])

    return min_keys_1, min_keys_2, np.array(min_keys_1 - min_keys_2)


def get_error_from_matching(matching, k=5):
    """
    Compute matching error = 1 - Pearson correlation between matched time indices.
    """
    from scipy.ndimage import median_filter
    x, y = matching[0], matching[1]
    smoothed_y = median_filter(y, mode="nearest", size=(k,))
    corr = pearsonr(x, smoothed_y).statistic
    return 1.0 - corr


# 7. AUDIO TRANSFORMATIONS & OBFUSCATIONS
# 7.1 In-Memory Transformations
# These operate directly on waveform arrays (y, sr)
# and are used when you already have audio loaded.

def change_tempo(y, sr, factor):
    """Change playback tempo (>1 faster, <1 slower)."""
    tmp_in, tmp_out = "tmp_tempo.wav", "tmp_tempo_out.wav"
    sf.write(tmp_in, y, sr)
    tform = Transformer()
    tform.tempo(factor)
    tform.build(tmp_in, tmp_out)
    y_out, _ = lb.load(tmp_out, sr=sr)
    return y_out


def change_pitch(y, sr, semitones):
    """Shift pitch by given semitones."""
    tmp_in, tmp_out = "tmp_pitch.wav", "tmp_pitch_out.wav"
    sf.write(tmp_in, y, sr)
    tform = Transformer()
    tform.pitch(semitones)
    tform.build(tmp_in, tmp_out)
    y_out, _ = lb.load(tmp_out, sr=sr)
    return y_out


def lowpass_filter(y, sr, cutoff=1000):
    """Apply low-pass filter (keep below cutoff Hz)."""
    tmp_in, tmp_out = "tmp_lp.wav", "tmp_lp_out.wav"
    sf.write(tmp_in, y, sr)
    tform = Transformer()
    tform.lowpass(cutoff)
    tform.build(tmp_in, tmp_out)
    y_out, _ = lb.load(tmp_out, sr=sr)
    return y_out


def highpass_filter(y, sr, cutoff=1000):
    """Apply high-pass filter (keep above cutoff Hz)."""
    tmp_in, tmp_out = "tmp_hp.wav", "tmp_hp_out.wav"
    sf.write(tmp_in, y, sr)
    tform = Transformer()
    tform.highpass(cutoff)
    tform.build(tmp_in, tmp_out)
    y_out, _ = lb.load(tmp_out, sr=sr)
    return y_out


def add_reverb(y, sr, reverberance=30):
    """Add reverberation effect."""
    tmp_in, tmp_out = "tmp_rev.wav", "tmp_rev_out.wav"
    sf.write(tmp_in, y, sr)
    tform = Transformer()
    tform.reverb(reverberance)
    tform.build(tmp_in, tmp_out)
    y_out, _ = lb.load(tmp_out, sr=sr)
    return y_out


def add_white_noise(y, level=0.01):
    """Add white Gaussian noise."""
    noise = np.random.randn(len(y))
    return y + level * noise


def add_pink_noise(y, level=0.01):
    """Add 1/f pink noise."""
    uneven = len(y) % 2
    X = np.random.randn(len(y)//2 + 1 + uneven)
    S = np.sqrt(np.arange(len(X)) + 1.0)
    y_pink = np.fft.irfft(X / S).real
    y_pink = y_pink[:len(y)]
    y_pink /= np.max(np.abs(y_pink))
    return y + level * y_pink


# 7.2 File-Based Obfuscations (SoX + ffmpeg)
# These operate on disk-level audio files (.ogg/.wav)
# used to simulate real-world encoding / playback perturbations.

import tempfile, os, uuid, gc, time
from sox import Transformer, Combiner
import soundfile as sf
import librosa as lb
import subprocess
import numpy as np


def run_shell_command(cmd):
    """Run shell command safely (for ffmpeg)."""
    try:
        subprocess.check_output(cmd)
        return 0
    except subprocess.CalledProcessError as e:
        print(f"[ffmpeg Error] {' '.join(cmd)} -> {e}")
        return 1


def ffmpeg_encode(input_file, output_file):
    """Convert WAV → OGG, but hide FFmpeg console output."""
    import subprocess

    cmd = ["ffmpeg", "-y", "-loglevel", "quiet", "-i", input_file, output_file]

    # Suppress stdout + stderr
    result = subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    return result.returncode


def ffmpeg_decode(input_file, output_file):
    """Convert OGG → WAV."""
    return run_shell_command(f"ffmpeg -y -i {input_file} {output_file}".split())


def generate_noise_with_sox(in_song, noise_file, noise_type, level):
    """Generate noise file using SoX synth (white/pink)."""
    try:
        extra_args = f"synth {noise_type} vol {level}".split()
        t = Transformer()
        t.build(in_song, noise_file, extra_args=extra_args)
        return 0
    except Exception as e:
        print(f"[SoX Noise Error] {e}")
        return 1


def apply_audio_transformation(song_name, transform_type, degree, directory="."):
    """
    Apply a chosen audio transformation using SoX or ffmpeg safely.
    Avoids recursion and stack overflow by running transformations
    in separate subprocesses.
    """
    import os, subprocess, uuid, time, gc
    from sox import Transformer, Combiner
    import soundfile as sf
    import librosa as lb

    input_dir = os.path.abspath(directory)
    base_ogg = os.path.join(input_dir, f"{song_name}.ogg")
    base_wav = os.path.join(input_dir, f"{song_name}.wav")

    # decode OGG → WAV
    subprocess.run(["ffmpeg", "-y", "-i", base_ogg, base_wav], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    output_wav = os.path.join(input_dir, f"{song_name}_{transform_type}.wav")
    output_ogg = os.path.join(input_dir, f"{song_name}_{transform_type}.ogg")

    print(f"[INFO] Applying transformation: {transform_type} (degree={degree})")

    try:
        if transform_type in ["whitenoise", "pinknoise"]:
            # generate and mix noise
            noise_file = os.path.join(input_dir, f"noise_{uuid.uuid4().hex[:6]}.wav")
            subprocess.run(["sox", "-n", noise_file, "synth", "whitenoise" if transform_type == "whitenoise" else "pinknoise", "vol", str(degree)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["sox", "-m", "-v", "1", base_wav, "-v", "1", noise_file, output_wav],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["ffmpeg", "-y", "-i", output_wav, output_ogg], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            os.remove(noise_file)
        else:
            # safe SoX transform
            tform = Transformer()
            if transform_type == "pitch":
                tform.pitch(degree)
            elif transform_type == "tempo":
                tform.tempo(degree)
            elif transform_type == "lowpass":
                tform.lowpass(int(degree))
            elif transform_type == "highpass":
                tform.highpass(int(degree))
            elif transform_type == "reverb":
                tform.reverb(reverberance=(degree * 100 if degree <= 1 else degree))
            else:
                print(f"[WARN] Unknown transform type: {transform_type}")
                return base_ogg
            tform.build(base_wav, output_wav)
            subprocess.run(["ffmpeg", "-y", "-i", output_wav, output_ogg], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        print(f"[SUCCESS] Transformation complete → {output_ogg}")
        return output_ogg

    except Exception as e:
        print(f"[ERROR] Transformation failed: {e}")
        return base_ogg

    finally:
        for f in [base_wav, output_wav]:
            if os.path.exists(f):
                os.remove(f)
        gc.collect()
        time.sleep(0.1)



# =====================================================
# 9. Evaluation Metrics: Accuracy, Precision, Recall, F1
# =====================================================

def compute_classification_metrics(results, threshold):
    """
    Evaluate binary classification metrics based on error threshold.
    results: list of (true_label, error)
        true_label: 1 for same track, 0 for different track
        error: float, matching error from compare_tracks
        returns: tp, tn, fp, fn, accuracy, precision, recall, f1
    """
    if len(results) == 0:
        print("No results to evaluate.")
        return 0, 0, 0, 0, 0, 0, 0, 0

    y_true = np.array([lbl for (lbl, err) in results])
    errors = np.array([err for (lbl, err) in results])
    y_pred = (errors < threshold).astype(int)

    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    total = len(y_true)
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    print("\n=== Classification metrics (threshold = {:.3f}) ===".format(threshold))
    print(f"Samples  : {total}")
    print(f"TP       : {tp}")
    print(f"TN       : {tn}")
    print(f"FP       : {fp}")
    print(f"FN       : {fn}")
    print(f"Accuracy : {accuracy:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall   : {recall:.3f}")
    print(f"F1-score : {f1:.3f}")

    # RETURN VALUES so caller can use them
    return tp, tn, fp, fn, accuracy, precision, recall, f1

#  Compare and Evaluate Tracks

def compare_tracks(y1, sr1, y2, sr2, lambda_value=0.3, show_plots=True):
    """
    Compare two tracks using window-wise Betti curve distances and correlation-based error.
    """
    fp1 = fingerprint_audio(y1, sr1)
    fp2 = fingerprint_audio(y2, sr2)

    distances_dict = compare_fingerprints(fp1, fp2)
    distances, keys_1, keys_2 = get_matrix_from_dict(distances_dict, fp1, fp2)
    d = {"distances": distances, "keys_1": keys_1, "keys_2": keys_2}

    weights = np.array([lambda_value, 1.0 - lambda_value])
    cost = np.dot(np.array(d["distances"]), weights)

    if show_plots:
        plt.figure(figsize=(5, 4))
        plt.imshow(cost)
        plt.title("Cost matrix C")
        plt.xlabel("Window index in s")
        plt.ylabel("Window index in s'")
        plt.colorbar()
        plt.tight_layout()
        plt.show()

    matching_delta_t = get_delta_t_matching(d, dimensions_weight=weights)

    if show_plots:
        plt.figure(figsize=(5, 5))
        plt.scatter(
            matching_delta_t[0],
            matching_delta_t[1],
            s=60,
            marker="o",
            edgecolors="b",
            facecolors="none",
        )
        plt.ylabel("t2")
        plt.xlabel("t1")
        plt.title("Matching scatter")
        plt.tight_layout()
        plt.show()

    error = get_error_from_matching(matching_delta_t)
    print(f"Matching error: {error:.4f}")
    return error

# DEMO RESULT SAVER  (for manual two-track demo only)

def save_demo_results(
        file_path,
        track1_name,
        track2_name,
        obf_type,
        threshold,
        error_12,
        obf_error,
        error_obf2,
        tp, tn, fp, fn,
        accuracy, precision, recall, f1
    ):
    """
    Save demo comparison results (Track1, Track2, Obfuscated Track1)
    including classification metrics.
    """
    try:
        with open(file_path, "w", encoding="utf-8") as f:
            f.write("Topological Audio Identification – Demo Results\n")
            f.write("====================================================\n\n")

            f.write(f"Track 1: {track1_name}\n")
            f.write(f"Track 2: {track2_name}\n")
            f.write(f"Obfuscation applied: {obf_type}\n\n")

            f.write(f"Threshold used: {threshold:.6f}\n\n")

            f.write("Matching Errors\n")
            f.write("------------------------------\n")
            f.write(f"Track 1 vs Track 2       : {error_12:.6f}\n")
            f.write(f"Track 1 vs Obfuscated 1  : {obf_error:.6f}\n")
            f.write(f"Obf 1 vs Track 2         : {error_obf2:.6f}\n\n")

            f.write("Classification Metrics\n")
            f.write("------------------------------\n")
            f.write(f"TP        : {tp}\n")
            f.write(f"TN        : {tn}\n")
            f.write(f"FP        : {fp}\n")
            f.write(f"FN        : {fn}\n")
            f.write(f"Accuracy  : {accuracy:.4f}\n")
            f.write(f"Precision : {precision:.4f}\n")
            f.write(f"Recall    : {recall:.4f}\n")
            f.write(f"F1 Score  : {f1:.4f}\n")

        print(f"\n📁 Demo results saved to: {file_path}\n")

    except Exception as e:
        print(f"[ERROR] Could not save demo results: {e}")

#   Main Execution Pipeline


def main():
    AUDIO_DIR = "."
    print("\n Topological Audio Identification \n")

    track1_name = input("Enter first track filename (e.g., jazzy.mp3): ").strip()
    track2_name = input("Enter second track filename (e.g., powerful.mp3): ").strip()

    # Load and extract short segments for fair comparison
    y1_full, sr1 = load_audio(f"{AUDIO_DIR}/{track1_name}")
    y2_full, sr2 = load_audio(f"{AUDIO_DIR}/{track2_name}")

    clip1 = extract_clip(y1_full, sr1, 10.0, 40.0)
    clip2 = extract_clip(y2_full, sr2, 5.0, 35.0)

    # Plot waveform and spectrograms
    plot_waveform(clip1, sr1, title="Waveform - Track 1")
    plot_spectrograms(clip1, sr1, label="Track 1")
    plot_spectrograms(clip2, sr2, label="Track 2")

    print("\nComputing Betti curves for both tracks...")
    # Track 1
    compute_betti_curves_from_track(clip1, sr1, label_prefix="Track 1")
    # Track 2
    compute_betti_curves_from_track(clip2, sr2, label_prefix="Track 2")


    # Compare two tracks
    print("\nComputing track similarity...")
    lambda_value = 0.3
    error_12 = compare_tracks(clip1, sr1, clip2, sr2, lambda_value=lambda_value, show_plots=True)

    #threshold = 5.0  # can be tuned experimentally
    threshold = load_learned_threshold()
    print(f"[INFO] Using threshold = {threshold}")
    if error_12 < threshold:
        print("✅ Same track (or very similar) under current threshold.")
    else:
        print("❌ Different tracks under current threshold.")

    # Apply transformation (obfuscation)
    available_obfuscations = [
        "lowpass", "highpass", "pitch", "tempo",
        "whitenoise", "pinknoise", "reverb"
    ]
    print("\nAvailable obfuscation types:", available_obfuscations)
    obf_type = input("Enter obfuscation type: ").strip().lower()
    degree = float(input(f"Enter degree for {obf_type} (e.g., 1.3 for pitch, 0.3 for noise): "))
    #obf_type = "pitch"
    #degree = 1.3  # adjust value here
    print(f"[INFO] Using obfuscation: {obf_type}, degree={degree}")

    temp_base = "clip1_temp"
    #save_audio(f"{AUDIO_DIR}/{temp_base}.ogg", clip1, sr1)
    #print(f"\n[DEBUG] Calling apply_audio_transformation with {obf_type} {degree}")
    #obf_path = apply_audio_transformation(temp_base, obf_type, degree, AUDIO_DIR)
    #clip1_obf, sr_obf = load_audio(obf_path)

    tmp_wav = os.path.join(AUDIO_DIR, f"{temp_base}.wav")
    tmp_ogg = os.path.join(AUDIO_DIR, f"{temp_base}.ogg")
    obf_ogg_path = None
    clip1_obf, sr_obf = None, None

    print(f"[DEBUG] Starting obfuscation sequence: type={obf_type} degree={degree}")

    # 1) Try to write a WAV safely (PCM 16)
    wrote_wav = False
    try:
        print(f"[DEBUG] Writing temp WAV -> {tmp_wav} ...")
        sf.write(tmp_wav, clip1, sr1, subtype="PCM_16")  # safer than writing OGG directly
        wrote_wav = True
        print("[DEBUG] WAV written successfully.")
    except Exception as e:
        print(f"[WARN] Failed to write temp WAV: {e}")

    # 2) If WAV written, try to create an OGG (ffmpeg) for apply_audio_transformation which expects an .ogg
    if wrote_wav:
        try:
            print(f"[DEBUG] Encoding WAV -> OGG via ffmpeg: {tmp_wav} -> {tmp_ogg}")
            ret = ffmpeg_encode(tmp_wav, tmp_ogg)
            if ret == 0 and os.path.exists(tmp_ogg):
                print("[DEBUG] OGG created successfully.")
            else:
                print(f"[WARN] ffmpeg_encode returned non-zero ({ret}) or file missing.")
        except Exception as e:
            print(f"[WARN] ffmpeg encode failed: {e}")

    # 3) If we have tmp_ogg, call file-based transformation; otherwise fall back to in-memory transform
    if os.path.exists(tmp_ogg):
        try:
            print(f"[DEBUG] Calling apply_audio_transformation on base '{temp_base}'")
            obf_ogg_path = apply_audio_transformation(temp_base, obf_type, degree, AUDIO_DIR)
            print(f"[DEBUG] apply_audio_transformation returned: {obf_ogg_path}")
        except Exception as e:
            print(f"[WARN] apply_audio_transformation failed: {e}")
            obf_ogg_path = None

    # 4) If file-based obfuscation succeeded, try to load the result; otherwise fall back to in-memory
    if obf_ogg_path and os.path.exists(obf_ogg_path):
        try:
            print(f"[DEBUG] Loading obfuscated audio from {obf_ogg_path}")
            clip1_obf, sr_obf = load_audio(obf_ogg_path)
            print("[DEBUG] Loaded obfuscated audio (file-based).")
        except Exception as e:
            print(f"[WARN] Failed loading obfuscated ogg: {e}")
            clip1_obf, sr_obf = None, None

    if clip1_obf is None:
        # In-memory fallback (avoids writing/ffmpeg/SoX)
        print("[DEBUG] Falling back to in-memory obfuscation.")
        try:
            if obf_type == "pitch":
                clip1_obf = change_pitch(clip1, sr1, degree)
            elif obf_type == "tempo":
                clip1_obf = change_tempo(clip1, sr1, degree)
            elif obf_type == "lowpass":
                clip1_obf = lowpass_filter(clip1, sr1, cutoff=int(degree))
            elif obf_type == "highpass":
                clip1_obf = highpass_filter(clip1, sr1, cutoff=int(degree))
            elif obf_type == "reverb":
                clip1_obf = add_reverb(clip1, sr1, reverberance=int(degree * 100) if degree <= 1 else int(degree))
            elif obf_type == "whitenoise":
                clip1_obf = add_white_noise(clip1, level=degree)
            elif obf_type == "pinknoise":
                clip1_obf = add_pink_noise(clip1, level=degree)
            else:
                print("[WARN] Unknown obfuscation type — using original clip.")
                clip1_obf = clip1
            sr_obf = sr1
            print("[DEBUG] In-memory obfuscation completed.")
        except Exception as e:
            print(f"[ERROR] In-memory obfuscation failed: {e}. Using original clip.")
            clip1_obf, sr_obf = clip1, sr1

    # 5) final safety: if still None, use original clip
    if clip1_obf is None:
        print("[ERROR] Obfuscated clip is None. Falling back to original.")
        clip1_obf, sr_obf = clip1, sr1

    # 6) cleanup temps (best-effort)
    for f in [tmp_wav, tmp_ogg, os.path.join(AUDIO_DIR, f"{temp_base}_{obf_type}.wav"),
              os.path.join(AUDIO_DIR, f"{temp_base}_{obf_type}.ogg")]:
        try:
            if f and os.path.exists(f):
                os.remove(f)
        except Exception:
            pass
    gc.collect()
    time.sleep(0.1)

    print("[DEBUG] Obfuscation sequence finished, proceeding to comparison.")

    print("\n🔹 Comparing original Track 1 vs Obfuscated Track 1 …")
    obf_error = compare_tracks(clip1, sr1, clip1_obf, sr_obf,
                               lambda_value=lambda_value, show_plots=True)

    status_1 = "✅ Same track after obfuscation." if obf_error < threshold else "❌ Different track after obfuscation."
    print(f"Result (Track 1 vs Obf 1): Matching Error = {obf_error:.4f} → {status_1}")

    # Track 1 vs Track 2
    print("\n🔹 Comparing original Track 1 vs Track 2 …")
    error_12 = compare_tracks(clip1, sr1, clip2, sr2,
                              lambda_value=lambda_value, show_plots=False)
    status_2 = "✅ Similar / same track" if error_12 < threshold else "❌ Different tracks"
    print(f"Result (Track 1 vs Track 2): Matching Error = {error_12:.4f} → {status_2}")

    # Obfuscated Track 1 vs Track 2
    print("\n🔹 Comparing Obfuscated Track 1 vs Track 2 …")
    error_obf2 = compare_tracks(clip1_obf, sr_obf, clip2, sr2,
                                lambda_value=lambda_value, show_plots=False)
    status_3 = "✅ Similar / same track" if error_obf2 < threshold else "❌ Different tracks"
    print(f"Result (Obf 1 vs Track 2): Matching Error = {error_obf2:.4f} → {status_3}")

    # -----------------------------------------------
    #  Collect all results and compute classification metrics
    # -----------------------------------------------
    results = [
        (1, obf_error),  # same track (Track1 vs obfuscated 1)
        (0, error_12),  # different (Track 1 vs Track 2)
        (0, error_obf2),  # different (Obf 1 vs Track 2)
    ]

    print("\n📊 Summary of Matching Errors")
    print("--------------------------------------------------")
    print(f"Track 1 vs Track 2              : {error_12:.4f}")
    print(f"Track 1 vs Obf 1               : {obf_error:.4f}")
    print(f"Obf 1 vs Track 2               : {error_obf2:.4f}")
    print("--------------------------------------------------")

    # Compute metrics and also capture values
    tp, tn, fp, fn, accuracy, precision, recall, f1 = compute_classification_metrics(results, threshold)

    # OPTIONAL: Ask user if they want to save
    choice = input("\nDo you want to save these demo results? (y/n): ").strip().lower()
    if choice == "y":
        filename = "demo_results_summary.txt"
        save_demo_results(
            filename,
            track1_name,
            track2_name,
            obf_type,
            threshold,
            error_12,
            obf_error,
            error_obf2,
            tp, tn, fp, fn,
            accuracy, precision, recall, f1
        )


if __name__ == "__main__":
    main()

