#  This file is part of NeuraLUT / ConvLUT reproduction.
#  Licensed under the Apache License 2.0.

import os
import json
import urllib.request
import tarfile
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset, random_split
from torchvision import datasets, transforms
from PIL import Image


# ============================================================================
# 1. CIFAR-10 Dataset (MLPerf Tiny split: 80/20 of 50k train -> 40k train, 10k val; 10k test)
# ============================================================================
def get_cifar10_datasets(data_dir: str, seed: int = 42) -> Dict[str, Dataset]:
    os.makedirs(data_dir, exist_ok=True)
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2023, 0.1994, 0.2010)

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    full_train_aug = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_transform)
    full_train_eval = datasets.CIFAR10(root=data_dir, train=True, download=False, transform=eval_transform)
    test_ds = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=eval_transform)

    # Deterministic 80/20 split of the 50,000 training images (40,000 train / 10,000 val)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(full_train_aug), generator=g).tolist()
    n_train = int(0.8 * len(full_train_aug))  # 40,000
    train_indices = perm[:n_train]
    val_indices = perm[n_train:]

    return {
        "train": Subset(full_train_aug, train_indices),
        "valid": Subset(full_train_eval, val_indices),
        "test": test_ds,
        "class_weights": None,
    }


# ============================================================================
# 2. Keyword Spotting (KWS) - Google Speech Commands v2 (12 classes, Mel Spectrogram 49x10)
# ============================================================================
KWS_WANTED_WORDS = ["down", "go", "left", "no", "off", "on", "right", "stop", "up", "yes"]
KWS_ALL_CLASSES = ["silence", "unknown"] + KWS_WANTED_WORDS  # 12 classes


def _compute_log_mel_spectrogram(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    window_size_ms: float = 30.0,
    window_stride_ms: float = 20.0,
    num_mel_bins: int = 10,
    lower_freq: float = 20.0,
    upper_freq: float = 4000.0,
) -> np.ndarray:
    """Computes a (49, 10) log-mel spectrogram from a 1-second (16,000 sample) waveform using pure NumPy/SciPy."""
    target_len = sample_rate
    if len(waveform) < target_len:
        waveform = np.pad(waveform, (0, target_len - len(waveform)), mode="constant")
    elif len(waveform) > target_len:
        waveform = waveform[:target_len]

    frame_len = int(round(sample_rate * window_size_ms / 1000.0))     # 480
    frame_step = int(round(sample_rate * window_stride_ms / 1000.0))  # 320
    num_frames = 1 + (target_len - frame_len) // frame_step           # 49
    fft_size = 512

    # Frame extraction
    indices = np.arange(0, frame_len)[None, :] + np.arange(0, num_frames * frame_step, frame_step)[:, None]
    frames = waveform[indices] * np.hamming(frame_len)[None, :]
    mag_spec = np.abs(np.fft.rfft(frames, n=fft_size, axis=1))  # (49, 257)
    pow_spec = (mag_spec ** 2) / fft_size

    # Mel filterbank (cached on function attribute for speed)
    cache_key = (sample_rate, fft_size, num_mel_bins, lower_freq, upper_freq)
    if getattr(_compute_log_mel_spectrogram, "_cache_key", None) != cache_key:
        def hz_to_mel(hz):
            return 2595.0 * np.log10(1.0 + hz / 700.0)
        def mel_to_hz(mel):
            return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

        mel_points = np.linspace(hz_to_mel(lower_freq), hz_to_mel(upper_freq), num_mel_bins + 2)
        hz_points = mel_to_hz(mel_points)
        bin_points = np.floor((fft_size + 1) * hz_points / sample_rate).astype(int)

        fbank = np.zeros((num_mel_bins, fft_size // 2 + 1), dtype=np.float32)
        for m in range(1, num_mel_bins + 1):
            f_m_minus = bin_points[m - 1]
            f_m = bin_points[m]
            f_m_plus = bin_points[m + 1]
            for k in range(f_m_minus, f_m):
                fbank[m - 1, k] = (k - f_m_minus) / max(1, (f_m - f_m_minus))
            for k in range(f_m, f_m_plus):
                fbank[m - 1, k] = (f_m_plus - k) / max(1, (f_m_plus - f_m))
        _compute_log_mel_spectrogram._fbank = fbank
        _compute_log_mel_spectrogram._cache_key = cache_key

    mel_energy = np.dot(pow_spec, _compute_log_mel_spectrogram._fbank.T)
    log_mel = np.log(np.maximum(mel_energy, 1e-6)).astype(np.float32)  # (49, 10)
    return log_mel


class KWSPrecomputedDataset(Dataset):
    def __init__(self, features: torch.Tensor, labels: torch.Tensor, training: bool = False) -> None:
        self.features = features  # (N, 1, 49, 10)
        self.labels = labels      # (N,)
        self.training = training

    def __len__(self) -> int:
        return self.labels.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        x = self.features[idx]
        if self.training:
            # Mild SpecAugment / time-frequency jitter for training generalization
            if torch.rand(1).item() < 0.3:
                x = x + 0.05 * torch.randn_like(x)
        return x, int(self.labels[idx].item())


def get_kws_datasets(data_dir: str, seed: int = 42) -> Dict[str, Optional[Dataset]]:
    """Downloads Google Speech Commands v0.02, precomputes (1, 49, 10) log-mel spectrograms,
    caches them as a single .pt tensor file on disk, and returns train/valid/test splits + class weights.
    """
    os.makedirs(data_dir, exist_ok=True)
    cache_pt = os.path.join(data_dir, "kws_speech_commands_v2_49x10.pt")

    if not os.path.exists(cache_pt):
        from scipy.io import wavfile
        raw_dir = os.path.join(data_dir, "speech_commands_v0.02")
        tar_path = os.path.join(data_dir, "speech_commands_v0.02.tar.gz")
        if not os.path.exists(tar_path):
            url = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
            print(f"Downloading Speech Commands v0.02 from {url} to {tar_path}...")
            urllib.request.urlretrieve(url, tar_path)

        import io
        print(f"Streaming {tar_path} in-memory into (49, 10) mel spectrograms (zero disk extraction)...")
        word_to_idx = {w: i + 2 for i, w in enumerate(KWS_WANTED_WORDS)}
        splits = {"train": ([], []), "valid": ([], []), "test": ([], [])}
        bg_noises = []

        with tarfile.open(tar_path, "r:gz") as tar:
            val_member = next(m for m in tar.getmembers() if m.name.endswith("validation_list.txt"))
            test_member = next(m for m in tar.getmembers() if m.name.endswith("testing_list.txt"))
            val_set = set(tar.extractfile(val_member).read().decode("utf-8").splitlines())
            test_set = set(tar.extractfile(test_member).read().decode("utf-8").splitlines())

            for idx, member in enumerate(tar.getmembers()):
                if not member.isfile() or not member.name.endswith(".wav"):
                    continue
                parts = [p for p in member.name.split("/") if p and p != "."]
                if len(parts) < 2:
                    continue
                entry, fname = parts[-2], parts[-1]
                rel_path = f"{entry}/{fname}"
                try:
                    wav_bytes = tar.extractfile(member).read()
                    sr, wav = wavfile.read(io.BytesIO(wav_bytes))
                    wav = wav.astype(np.float32) / 32768.0
                except Exception:
                    continue

                if entry == "_background_noise_":
                    bg_noises.append(wav)
                    continue

                label = word_to_idx.get(entry, 1)  # 1 = "unknown"
                if rel_path in val_set:
                    split_name = "valid"
                elif rel_path in test_set:
                    split_name = "test"
                else:
                    split_name = "train"

                spec = _compute_log_mel_spectrogram(wav, sample_rate=sr)
                splits[split_name][0].append(spec)
                splits[split_name][1].append(label)
                if (idx + 1) % 20000 == 0:
                    print(f"  [KWS] Processed {idx + 1} audio members...")

        # Synthesize "silence" class (class 0) by slicing background noise tracks
        rng = np.random.RandomState(seed)
        for split_name, n_silence in [("train", 2300), ("valid", 260), ("test", 260)]:
            for _ in range(n_silence):
                if len(bg_noises) > 0:
                    bg = bg_noises[rng.randint(0, len(bg_noises))]
                    start = rng.randint(0, max(1, len(bg) - 16000))
                    clip = bg[start : start + 16000] * rng.uniform(0.0, 0.5)
                else:
                    clip = np.zeros(16000, dtype=np.float32)
                spec = _compute_log_mel_spectrogram(clip, sample_rate=16000)
                splits[split_name][0].append(spec)
                splits[split_name][1].append(0)

        saved_data = {}
        for split_name in ["train", "valid", "test"]:
            x_arr = np.stack(splits[split_name][0], axis=0)[:, None, :, :]  # (N, 1, 49, 10)
            y_arr = np.array(splits[split_name][1], dtype=np.int64)
            saved_data[f"{split_name}_x"] = torch.from_numpy(x_arr)
            saved_data[f"{split_name}_y"] = torch.from_numpy(y_arr)

        # Normalize using training mean & std
        mean = saved_data["train_x"].mean()
        std = saved_data["train_x"].std() + 1e-6
        for split_name in ["train", "valid", "test"]:
            saved_data[f"{split_name}_x"] = (saved_data[f"{split_name}_x"] - mean) / std

        torch.save(saved_data, cache_pt)
        print(f"Saved precomputed KWS dataset to {cache_pt}")

    data = torch.load(cache_pt, map_location="cpu")
    train_y = data["train_y"]
    # Compute damped inverse-frequency class weights so "unknown" (~60% of clips) is not under-weighted at low fan-in F*
    counts = torch.bincount(train_y, minlength=12).float().clamp(min=1.0)
    class_weights = (counts.sum() / (12.0 * counts)).pow(0.25)

    return {
        "train": KWSPrecomputedDataset(data["train_x"], data["train_y"], training=True),
        "valid": KWSPrecomputedDataset(data["valid_x"], data["valid_y"], training=False),
        "test": KWSPrecomputedDataset(data["test_x"], data["test_y"], training=False),
        "class_weights": class_weights,
    }


# ============================================================================
# 3. Visual Wake Words (VWW) - vw_coco2014_96 (96x96 RGB binary person detection, 80/10/10 split)
# ============================================================================
def _build_vww_tensor_from_coco2014(data_dir: str, cache_pt: str) -> None:
    """Builds vww_coco2014_96_uint8.pt (96x96 RGB person/non_person) directly in-memory from
    official MS COCO 2014 zip archives without creating 123k individual JPEG files on disk.
    Follows Chowdhery et al. (arXiv:1906.05721) & MLPerf Tiny VWW specification:
    - Positive label ('person', label=1) if any non-iscrowd person annotation has bbox area >= 0.5% of image area.
    - Negative label ('non_person', label=0) otherwise.
    """
    import zipfile
    import io

    ann_zip = os.path.join(data_dir, "annotations_trainval2014.zip")
    if not os.path.exists(ann_zip):
        url = "http://images.cocodataset.org/annotations/annotations_trainval2014.zip"
        print(f"Downloading {url}...")
        urllib.request.urlretrieve(url, ann_zip)

    person_img_ids = set()
    all_img_info = {}  # img_id -> (file_name, width * height)

    print("Parsing COCO 2014 annotations for VWW labels...")
    with zipfile.ZipFile(ann_zip, "r") as zf:
        for split_json in ["annotations/instances_train2014.json", "annotations/instances_val2014.json"]:
            with zf.open(split_json) as f:
                data = json.load(f)
            for img in data["images"]:
                all_img_info[img["id"]] = (img["file_name"], float(img["width"] * img["height"]))
            for ann in data["annotations"]:
                if ann["category_id"] == 1 and not ann.get("iscrowd", 0):
                    img_id = ann["id"] if "image_id" not in ann else ann["image_id"]
                    _, img_area = all_img_info.get(img_id, ("", 1.0))
                    # VWW threshold: bounding box area >= 0.5% of total image area
                    if ann["area"] / max(1.0, img_area) >= 0.005:
                        person_img_ids.add(img_id)

    fname_to_label = {}
    for img_id, (fname, _) in all_img_info.items():
        fname_to_label[fname] = 1 if img_id in person_img_ids else 0

    n_expected = len(fname_to_label)
    imgs_uint8 = torch.empty((n_expected, 3, 96, 96), dtype=torch.uint8)
    labels_long = torch.empty((n_expected,), dtype=torch.long)
    write_idx = 0

    for split_name in ["val2014", "train2014"]:
        zip_path = os.path.join(data_dir, f"{split_name}.zip")
        if not os.path.exists(zip_path):
            url = f"http://images.cocodataset.org/zips/{split_name}.zip"
            print(f"Downloading {url} to {zip_path}...")
            urllib.request.urlretrieve(url, zip_path)

        print(f"Streaming and resizing {split_name}.zip into 96x96 VWW tensor...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = [m for m in zf.namelist() if m.endswith(".jpg")]
            for idx, member in enumerate(members):
                fname = os.path.basename(member)
                lbl = fname_to_label.get(fname)
                if lbl is None or write_idx >= n_expected:
                    continue
                raw_bytes = zf.read(member)
                try:
                    with Image.open(io.BytesIO(raw_bytes)) as im:
                        im_rgb = im.convert("RGB").resize((96, 96), Image.BILINEAR)
                        arr = np.asarray(im_rgb, dtype=np.uint8)
                        imgs_uint8[write_idx] = torch.from_numpy(arr).permute(2, 0, 1)
                        labels_long[write_idx] = lbl
                        write_idx += 1
                except Exception:
                    continue
                if (idx + 1) % 10000 == 0:
                    print(f"  [{split_name}] Processed {idx + 1}/{len(members)} images (total={write_idx})...")
        try:
            os.remove(zip_path)
        except OSError:
            pass

    imgs_uint8 = imgs_uint8[:write_idx].contiguous()
    labels_long = labels_long[:write_idx].contiguous()
    torch.save({"images": imgs_uint8, "labels": labels_long, "classes": ["non_person", "person"]}, cache_pt)
    print(f"Saved {cache_pt} with {write_idx} images.")


def get_vww_datasets(data_dir: str, seed: int = 42) -> Dict[str, Optional[Dataset]]:
    """Loads or builds MLPerf Tiny vw_coco2014_96 (96x96 RGB) and creates 80/10/10 splits."""
    os.makedirs(data_dir, exist_ok=True)
    cache_pt = os.path.join(data_dir, "vww_coco2014_96_uint8.pt")

    if not os.path.exists(cache_pt):
        _build_vww_tensor_from_coco2014(data_dir, cache_pt)

    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    packed = torch.load(cache_pt, map_location="cpu")
    images_u8 = packed["images"]
    labels_t = packed["labels"]

    class VWWPrecomputedDataset(Dataset):
        def __init__(self, indices, training: bool = False):
            self.indices = indices
            self.training = training
            self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
            self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

        def __len__(self) -> int:
            return len(self.indices)

        def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
            real_idx = self.indices[idx]
            x = images_u8[real_idx].float() / 255.0
            if self.training:
                if torch.rand(1).item() < 0.5:
                    x = torch.flip(x, dims=[2])
                # Random crop with padding=6
                x_pad = F.pad(x, (6, 6, 6, 6), mode="constant", value=0.0)
                top = int(torch.randint(0, 13, (1,)).item())
                left = int(torch.randint(0, 13, (1,)).item())
                x = x_pad[:, top : top + 96, left : left + 96]
            x = (x - self.mean) / self.std
            return x, int(labels_t[real_idx].item())

    # Section 6: "split 80/10/10 into train, validation, and test subsets"
    n_total = len(labels_t)
    n_train = int(0.8 * n_total)
    n_val = int(0.1 * n_total)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_total, generator=g).tolist()

    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]

    return {
        "train": VWWPrecomputedDataset(train_idx, training=True),
        "valid": VWWPrecomputedDataset(val_idx, training=False),
        "test": VWWPrecomputedDataset(test_idx, training=False),
        "class_weights": None,
    }
