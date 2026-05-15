# %% [markdown]
# python3 mri_2d_epilepsy_preprocessing_notebook.py --input-root /Users/dakshsingh/IP/data1/raw_data --output-root /Users/dakshsingh/IP/processed

"""
# Brain MRI to 2D Slice Preprocessing Pipeline for Epilepsy Detection

This notebook-style Python file implements a complete preprocessing pipeline for
turning 3D brain MRI volumes in `.nii.gz` format into 2D axial PNG slices for
training a 2D CNN.

The design is also adapted to be **IDEAS-inspired**, using the paper
"The Imaging Database for Epilepsy And Surgery (IDEAS)" as a structural
preprocessing reference.

Concrete ideas borrowed from the paper:

- `T1w` is treated as the main structural reference sequence.
- `FLAIR` is treated as an optional companion sequence.
- when both are present in the same session, they should be aligned in the same
  space and orientation before analysis
- brain-focused masking is preferred over exporting the whole head
- de-facing / non-brain suppression can be approximated by multiplying the MRI
  by a dilated binarized brain mask

What this notebook does not reproduce exactly from the paper:

- FreeSurfer `recon-all`
- FastSurfer labeling
- ANTs deformable registration
- ATROPOS-based resection-mask generation
- manual surface edits and manual QC corrections

Those are external neuroimaging pipelines. Here we approximate the same intent
with the lighter stack you requested.

What this pipeline does:

1. Recursively scans a BIDS-like dataset directory.
2. Finds MRI `.nii.gz` files, especially structural `T1w` and `FLAIR` volumes.
3. Loads volumes safely with `nibabel`.
4. Handles corrupted, empty, and unsupported files without crashing.
5. Canonicalizes orientation so axial slicing is consistent.
6. When both exist in a session, aligns `FLAIR` to the `T1w` reference so both
   modalities share the same space and orientation.
7. Applies medical-imaging-friendly preprocessing:
   - percentile clipping
   - Gaussian denoising (optional)
   - simple brain masking / approximate skull stripping
   - background removal
   - resampling to a consistent voxel spacing
   - automatic crop around the brain
   - z-score normalization
   - min-max normalization
8. Extracts axial slices, removes near-empty slices, resizes them to `224 x 224`,
   and saves them as grayscale PNG files.
9. Builds a CSV manifest for PyTorch.
10. Provides a custom `torch.utils.data.Dataset` and example `DataLoader`s.
11. Prints dataset statistics and class distribution.

Why 2D preprocessing can be useful:

- 2D CNNs are easier to train than 3D CNNs and need much less GPU memory.
- They allow faster experimentation, especially when the dataset is not huge.
- They make it easier to debug preprocessing and data leakage.
- They can be a strong baseline before moving to 2.5D or full 3D models.

How axial / coronal / sagittal slicing differ:

- Axial slices cut the brain from bottom to top, like horizontal layers.
- Coronal slices cut from front to back.
- Sagittal slices cut from left to right.

This pipeline extracts **axial slices**, which are common for structural brain MRI
classification because they preserve left-right anatomy and often show hippocampal
and temporal-lobe patterns relevant to epilepsy.

Common MRI preprocessing pitfalls:

- Mixing patients across train and test at the slice level, causing leakage.
- Ignoring voxel spacing, which makes anatomy inconsistent across scanners.
- Using horizontal flips in a task where left-right laterality matters.
- Keeping many blank slices that add noise and class imbalance.
- Applying normalization before clipping strong outliers.
- Treating diffusion MRI or other 4D acquisitions like simple 3D structural scans.
- Forgetting to harmonize orientation before extracting slices.

If `TorchIO` or `MONAI` are installed, this file also shows how they can be used
for medical-imaging-specific transforms. The core pipeline works even without them.
"""

# %% [markdown]
"""
## Optional installation notes

If any package is missing in your environment, install it before running:

```bash
pip install nibabel numpy matplotlib pillow opencv-python torch torchvision scipy
pip install torchio monai
pip install hd-bet          # deep-learning skull stripping (GPU recommended, CPU works)
```

`TorchIO` and `MONAI` are optional in this script. The main pipeline has a fallback
implementation using `nibabel`, `numpy`, `scipy`, `opencv`, `PIL`, and `torch`.

`HD-BET` is also optional. When installed, it replaces the simple morphological brain
mask with a trained deep learning model that generalises well across scanners and MRI
protocols. If HD-BET is not installed, the pipeline automatically falls back to the
lightweight threshold-based mask.
"""

# %%
import csv
import math
import random
import shutil
import tempfile
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
from PIL import Image
from nibabel.processing import resample_from_to
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_fill_holes,
    binary_opening,
    gaussian_filter,
    label as nd_label,
    zoom,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

try:
    import torchio as tio

    HAS_TORCHIO = True
except ImportError:
    HAS_TORCHIO = False

try:
    from monai.transforms import Compose as MonaiCompose
    from monai.transforms import EnsureChannelFirst, ScaleIntensityRangePercentiles, Spacing

    HAS_MONAI = True
except ImportError:
    HAS_MONAI = False

try:
    from hd_bet import run_hd_bet

    HAS_HDBET = True
except ImportError:
    HAS_HDBET = False

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


# %% [markdown]
"""
## Configuration

All high-level preprocessing choices live in a single dataclass so the pipeline is
easy to tune and reuse across experiments.
"""


# %%
@dataclass
class PreprocessingConfig:
    """Container for all pipeline settings."""

    input_root: Path = Path("dataset")
    output_root: Path = Path("processed")

    # By default we focus on anatomical structural MRI for 2D CNN slice training.
    allowed_modalities: Tuple[str, ...] = ("T1w", "FLAIR")
    anat_only: bool = True
    max_files: Optional[int] = None

    # MRI preprocessing settings.
    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    target_size: Tuple[int, int] = (224, 224)
    percentile_clip: Tuple[float, float] = (1.0, 99.0)
    gaussian_sigma: float = 0.5
    apply_histogram_equalization: bool = False
    apply_brain_mask: bool = True
    apply_center_crop: bool = True
    crop_margin_voxels: int = 5
    brain_mask_dilation_iters: int = 6
    remove_near_empty_slices: bool = True
    min_foreground_fraction: float = 0.01
    min_slice_nonzero_threshold: float = 0.05

    # File handling.
    save_png_compression: int = 3
    preview_figure_path: Optional[Path] = None
    allow_4d_first_volume: bool = False

    # Train / val / test splitting at the patient level.
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42

    # Optional external labels.
    labels_csv: Optional[Path] = None
    subject_column: str = "subject"
    session_column: str = "session"
    label_column: str = "label"

    # Optional known class names that may already appear in folder names.
    known_class_names: Tuple[str, ...] = (
        "epilepsy",
        "control",
        "healthy",
        "normal",
        "patient",
        "case",
    )

    # Optional use of medical-imaging libraries when available.
    prefer_torchio_if_available: bool = False
    prefer_monai_if_available: bool = False

    # HD-BET skull stripping settings (used when hd-bet is installed).
    use_hdbet: bool = True
    hdbet_device: str = "cpu"   # "cpu" or "0" / "cuda" for GPU
    hdbet_mode: str = "fast"    # "fast" or "accurate"
    hdbet_do_tta: bool = False  # test-time augmentation; slower but more robust

    # IDEAS-style structural handling.
    use_t1_as_reference: bool = True

    def __post_init__(self) -> None:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")


# %% [markdown]
"""
## Helper utilities

These functions keep path parsing, labels, numeric normalization, and file-system
logic clean and reusable.
"""


# %%
def seed_everything(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def canonical_subject_name(subject: str) -> str:
    """Convert `sub-1` or `1` into a stable `patient001` style identifier."""
    subject = subject.replace("sub-", "")
    digits = "".join(ch for ch in subject if ch.isdigit())
    if digits:
        return f"patient{int(digits):03d}"
    return subject


def extract_bids_entities(path: Path) -> Dict[str, str]:
    """Extract common BIDS entities such as subject, session, and modality."""
    subject = next((part for part in path.parts if part.startswith("sub-")), "sub-unknown")
    session = next((part for part in path.parts if part.startswith("ses-")), "ses-unknown")

    filename = path.name
    modality = "unknown"
    for candidate in ("T1w", "FLAIR"):
        if filename.endswith(f"_{candidate}.nii.gz"):
            modality = candidate
            break

    return {
        "subject": subject,
        "session": session,
        "modality": modality,
        "patient_id": canonical_subject_name(subject),
    }


def load_label_lookup(config: PreprocessingConfig) -> Dict[Tuple[str, str], str]:
    """Load an optional subject/session to label mapping from CSV."""
    lookup: Dict[Tuple[str, str], str] = {}
    if config.labels_csv is None:
        return lookup

    labels_csv = Path(config.labels_csv)
    if not labels_csv.exists():
        warnings.warn(f"Labels CSV not found: {labels_csv}. Proceeding without labels.")
        return lookup

    with labels_csv.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            subject = str(row.get(config.subject_column, "")).strip()
            session = str(row.get(config.session_column, "")).strip()
            label = str(row.get(config.label_column, "")).strip()
            if not subject or not label:
                continue

            if not subject.startswith("sub-"):
                subject = f"sub-{subject}"
            if session and not session.startswith("ses-"):
                session = f"ses-{session}"
            if not session:
                session = "ses-unknown"

            lookup[(subject, session)] = label

    return lookup


def infer_label(path: Path, entities: Dict[str, str], label_lookup: Dict[Tuple[str, str], str], config: PreprocessingConfig) -> str:
    """Infer class label from CSV first, then from known folder names, else unknown."""
    lookup_key = (entities["subject"], entities["session"])
    if lookup_key in label_lookup:
        return label_lookup[lookup_key]

    parts_lower = [part.lower() for part in path.parts]
    for known_name in config.known_class_names:
        if known_name.lower() in parts_lower:
            return known_name.lower()

    return "unknown"


def ensure_output_dirs(output_root: Path) -> None:
    """Create split folders eagerly so later writes are straightforward."""
    for split in ("train", "val", "test"):
        (output_root / split).mkdir(parents=True, exist_ok=True)


def print_volume_info(path: Path, volume: np.ndarray, spacing: Tuple[float, float, float]) -> None:
    """Print file path, shape, and voxel spacing for traceability."""
    print(f"[INFO] {path}")
    print(f"       shape={tuple(int(x) for x in volume.shape)} spacing={tuple(float(x) for x in spacing)}")


def robust_nonzero_values(array: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Return a stable set of signal voxels for normalization and clipping."""
    data = array if mask is None else array[mask > 0]
    data = data[np.isfinite(data)]
    if data.size == 0:
        return data
    nonzero = data[np.abs(data) > 1e-8]
    return nonzero if nonzero.size > 0 else data


def clip_percentiles(volume: np.ndarray, lower_pct: float, upper_pct: float) -> np.ndarray:
    """Clip intensity outliers using percentile clipping on nonzero signal."""
    signal = robust_nonzero_values(volume)
    if signal.size == 0:
        return np.zeros_like(volume, dtype=np.float32)
    low = np.percentile(signal, lower_pct)
    high = np.percentile(signal, upper_pct)
    if math.isclose(float(low), float(high)):
        return np.clip(volume, low, high).astype(np.float32)
    return np.clip(volume, low, high).astype(np.float32)


def zscore_normalize(volume: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Apply z-score normalization using brain voxels when available."""
    signal = robust_nonzero_values(volume, mask)
    if signal.size == 0:
        return np.zeros_like(volume, dtype=np.float32)

    mean = float(signal.mean())
    std = float(signal.std())
    if std < 1e-8:
        return np.zeros_like(volume, dtype=np.float32)

    normalized = (volume - mean) / std
    if mask is not None:
        normalized = normalized * mask.astype(np.float32)
    return normalized.astype(np.float32)


def minmax_normalize(volume: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Scale intensities to [0, 1], again preferring in-brain voxels."""
    signal = robust_nonzero_values(volume, mask)
    if signal.size == 0:
        return np.zeros_like(volume, dtype=np.float32)

    low = float(signal.min())
    high = float(signal.max())
    if math.isclose(low, high):
        scaled = np.zeros_like(volume, dtype=np.float32)
    else:
        scaled = (volume - low) / (high - low)

    scaled = np.clip(scaled, 0.0, 1.0)
    if mask is not None:
        scaled = scaled * mask.astype(np.float32)
    return scaled.astype(np.float32)


# %% [markdown]
"""
## Volume discovery and safe MRI loading

This section scans the dataset recursively and loads MRI volumes safely. Files that
are corrupted, empty, unsupported, or not truly 3D structural MRI are skipped.
"""


# %%
def discover_nifti_files(config: PreprocessingConfig) -> List[Path]:
    """Recursively collect candidate `.nii.gz` files from the dataset root."""
    input_root = Path(config.input_root)
    if not input_root.exists():
        raise FileNotFoundError(f"Input dataset root does not exist: {input_root}")

    candidates: List[Path] = []
    for path in input_root.rglob("*.nii.gz"):
        if config.anat_only and "anat" not in path.parts:
            continue

        if config.allowed_modalities:
            if not any(path.name.endswith(f"_{modality}.nii.gz") for modality in config.allowed_modalities):
                continue

        candidates.append(path)
        if config.max_files is not None and len(candidates) >= config.max_files:
            break

    return sorted(candidates)


def safe_load_mri(path: Path, allow_4d_first_volume: bool = False) -> Tuple[np.ndarray, Tuple[float, float, float], nib.Nifti1Image]:
    """Safely load a NIfTI volume and return canonicalized data, spacing, and image."""
    try:
        image = nib.load(str(path))
        image = nib.as_closest_canonical(image)
        volume = np.asarray(image.get_fdata(dtype=np.float32))
        spacing = tuple(float(x) for x in image.header.get_zooms()[:3])
    except Exception as exc:
        raise RuntimeError(f"Failed to load {path}: {exc}") from exc

    volume = np.nan_to_num(volume, nan=0.0, posinf=0.0, neginf=0.0)

    if volume.ndim == 4:
        if allow_4d_first_volume:
            volume = volume[..., 0]
        else:
            raise ValueError(
                "Encountered a 4D volume. This usually happens for DWI or fMRI. "
                "Set `allow_4d_first_volume=True` only if you intentionally want "
                "to use the first volume."
            )

    volume = np.squeeze(volume)
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D MRI after squeezing, found shape {volume.shape}")

    if volume.size == 0:
        raise ValueError("Volume is empty.")

    signal = robust_nonzero_values(volume)
    if signal.size == 0:
        raise ValueError("Volume contains only zeros or invalid values.")

    return volume.astype(np.float32), spacing, image


# %% [markdown]
"""
## Brain masking, resampling, and cropping

Why resampling matters:

- MRI datasets often come from different scanners and protocols.
- Two volumes can have the same matrix size but very different voxel spacing.
- A model trained on inconsistent anatomy scale often generalizes poorly.

This pipeline resamples each volume to a consistent voxel spacing, such as `1 x 1 x 1 mm`,
before extracting slices. That makes the anatomy more comparable across subjects.

Skull stripping uses **HD-BET** when the `hd-bet` package is installed and
`config.use_hdbet` is `True`. HD-BET is a deep learning-based tool that works well
across scanners and field strengths without parameter tuning. When HD-BET is not
available the pipeline falls back to a lightweight morphological approximation.
"""


# %%
def create_simple_brain_mask(volume_01: np.ndarray) -> np.ndarray:
    """Create a simple approximate brain mask from a normalized 3D volume.

    The steps are intentionally lightweight:
    1. Threshold the non-background intensities.
    2. Apply opening / closing to reduce noise.
    3. Fill holes.
    4. Keep the largest connected component.

    This is not a perfect skull stripping method, but it is a safe baseline.
    """
    signal = robust_nonzero_values(volume_01)
    if signal.size == 0:
        return np.zeros_like(volume_01, dtype=bool)

    # Higher threshold to exclude skull/scalp — critical for FLAIR where
    # subcutaneous fat and skull are also bright.
    threshold = float(np.percentile(signal, 40))
    threshold = max(threshold, 0.20)

    mask = volume_01 > threshold
    structure = np.ones((3, 3, 3), dtype=bool)

    # Erode aggressively first to sever the thin skull ring from brain tissue,
    # then select the largest component (brain), then dilate back.
    mask = binary_opening(mask, structure=structure, iterations=2)
    mask = binary_fill_holes(mask)

    labeled, num_features = nd_label(mask)
    if num_features == 0:
        return np.zeros_like(volume_01, dtype=bool)

    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    largest_label = int(np.argmax(counts))
    largest_mask = labeled == largest_label

    # Recover tissue lost during erosion without letting skull back in.
    largest_mask = binary_dilation(largest_mask, structure=structure, iterations=2)
    largest_mask = binary_closing(largest_mask, structure=structure)
    largest_mask = binary_fill_holes(largest_mask)
    return largest_mask.astype(bool)


def create_hdbet_brain_mask(
    nifti_image: nib.Nifti1Image,
    config: "PreprocessingConfig",
) -> np.ndarray:
    """Extract a brain mask using HD-BET (deep learning skull stripping).

    HD-BET is called with temporary files so the main pipeline stays in-memory.
    The resulting binary mask is returned as a boolean numpy array in the same
    spatial layout as `nifti_image`.

    Falls back to `create_simple_brain_mask` if HD-BET fails for any reason so
    the pipeline never hard-crashes on a single volume.
    """
    tmpdir = tempfile.mkdtemp(prefix="hdbet_")
    try:
        input_path = Path(tmpdir) / "input.nii.gz"
        output_path = Path(tmpdir) / "output.nii.gz"
        nib.save(nifti_image, str(input_path))

        run_hd_bet(
            [str(input_path)],
            [str(output_path)],
            mode=config.hdbet_mode,
            device=config.hdbet_device,
            do_tta=config.hdbet_do_tta,
            keep_mask=True,
            overwrite_existing=True,
        )

        # HD-BET writes the mask to <output_stem>_mask.nii.gz.
        mask_path = Path(tmpdir) / "output_mask.nii.gz"
        mask_image = nib.load(str(mask_path))
        mask_image = nib.as_closest_canonical(mask_image)
        mask = np.asarray(mask_image.get_fdata(dtype=np.float32)) > 0.5
        return mask.astype(bool)
    except Exception as exc:
        warnings.warn(
            f"HD-BET failed ({exc}). Falling back to simple brain mask."
        )
        temp_volume = minmax_normalize(
            np.asarray(nifti_image.get_fdata(dtype=np.float32))
        )
        return create_simple_brain_mask(temp_volume)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def dilate_brain_mask(mask: np.ndarray, iterations: int = 6) -> np.ndarray:
    """Dilate a binary brain mask to approximate the paper's de-facing step.

    The IDEAS paper states that faces were removed by multiplying images with a
    dilated binarized brain mask. This helper mirrors that idea with a simple
    morphological dilation.
    """
    if iterations <= 0:
        return mask.astype(bool)

    structure = np.ones((3, 3, 3), dtype=bool)
    return binary_dilation(mask.astype(bool), structure=structure, iterations=iterations).astype(bool)


def resample_volume_to_spacing(volume: np.ndarray, current_spacing: Tuple[float, float, float], target_spacing: Tuple[float, float, float], order: int = 1) -> np.ndarray:
    """Resample a 3D volume to a consistent voxel spacing.

    `zoom` factors are based on physical spacing:
        new_shape = old_shape * (old_spacing / target_spacing)
    """
    zoom_factors = tuple(cs / ts for cs, ts in zip(current_spacing, target_spacing))
    return zoom(volume, zoom=zoom_factors, order=order).astype(np.float32)


def bounding_box_from_mask(mask: np.ndarray, margin: int = 5) -> Optional[Tuple[slice, slice, slice]]:
    """Find a 3D bounding box around the foreground mask."""
    coords = np.argwhere(mask > 0)
    if coords.size == 0:
        return None

    mins = np.maximum(coords.min(axis=0) - margin, 0)
    maxs = np.minimum(coords.max(axis=0) + margin + 1, np.array(mask.shape))

    return tuple(slice(int(mins[i]), int(maxs[i])) for i in range(3))  # type: ignore[return-value]


def crop_volume(volume: np.ndarray, bbox: Optional[Tuple[slice, slice, slice]]) -> np.ndarray:
    """Crop a volume using a previously computed bounding box."""
    if bbox is None:
        return volume
    return volume[bbox].astype(np.float32)


def align_volume_to_reference(
    moving_image: nib.Nifti1Image,
    reference_image: nib.Nifti1Image,
    interpolation_order: int = 1,
) -> Tuple[np.ndarray, Tuple[float, float, float], nib.Nifti1Image]:
    """Resample a moving image into the T1 reference grid.

    This is an IDEAS-inspired approximation of keeping T1 and FLAIR aligned in
    the same space and orientation before downstream preprocessing.
    """
    aligned_image = resample_from_to(moving_image, reference_image, order=interpolation_order)
    aligned_image = nib.as_closest_canonical(aligned_image)
    aligned_volume = np.asarray(aligned_image.get_fdata(dtype=np.float32))
    aligned_volume = np.nan_to_num(aligned_volume, nan=0.0, posinf=0.0, neginf=0.0)
    spacing = tuple(float(x) for x in aligned_image.header.get_zooms()[:3])
    return aligned_volume.astype(np.float32), spacing, aligned_image


def build_optional_medical_volume_transform(config: PreprocessingConfig):
    """Build an optional TorchIO or MONAI transform pipeline if available.

    This helper is not required for the core pipeline, but it is useful when
    you want to compare manual preprocessing against dedicated medical
    imaging libraries.
    """
    if config.prefer_torchio_if_available and HAS_TORCHIO:
        return "torchio_available"

    if config.prefer_monai_if_available and HAS_MONAI:
        return MonaiCompose(
            [
                EnsureChannelFirst(channel_dim="no_channel"),
                Spacing(pixdim=config.target_spacing, mode="bilinear"),
                ScaleIntensityRangePercentiles(
                    lower=config.percentile_clip[0],
                    upper=config.percentile_clip[1],
                    b_min=0.0,
                    b_max=1.0,
                    clip=True,
                ),
            ]
        )

    return None


# %% [markdown]
"""
## Slice extraction and 2D preprocessing

The 3D preprocessing happens first so slice extraction is consistent. Then each axial
slice is cleaned up and converted to a `224 x 224` grayscale PNG.
"""


# %%
def to_uint8_image(slice_2d: np.ndarray) -> np.ndarray:
    """Convert a normalized [0, 1] slice to an 8-bit grayscale image."""
    slice_2d = np.clip(slice_2d, 0.0, 1.0)
    return (slice_2d * 255.0).astype(np.uint8)


def histogram_equalize_gray(image_uint8: np.ndarray) -> np.ndarray:
    """Apply histogram equalization to a grayscale image."""
    return cv2.equalizeHist(image_uint8)


def is_slice_informative(slice_2d: np.ndarray, min_fraction: float, threshold: float) -> bool:
    """Reject slices that contain too little foreground signal."""
    foreground_fraction = float((slice_2d > threshold).mean())
    return foreground_fraction >= min_fraction


def resize_grayscale_image(image_uint8: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """Resize a grayscale slice to the CNN input size."""
    width, height = target_size[1], target_size[0]
    resized = cv2.resize(image_uint8, (width, height), interpolation=cv2.INTER_AREA)
    return resized.astype(np.uint8)


def preprocess_slice(slice_2d: np.ndarray, config: PreprocessingConfig) -> np.ndarray:
    """Prepare a single axial slice for PNG export."""
    image_uint8 = to_uint8_image(slice_2d)
    if config.apply_histogram_equalization:
        image_uint8 = histogram_equalize_gray(image_uint8)
    image_uint8 = resize_grayscale_image(image_uint8, config.target_size)
    return image_uint8


def extract_axial_slices(volume: np.ndarray) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield axial slices one by one from a 3D volume."""
    for slice_idx in range(volume.shape[2]):
        yield slice_idx, volume[:, :, slice_idx]


def save_png(image_uint8: np.ndarray, path: Path, compression: int = 3) -> None:
    """Save a grayscale PNG using Pillow."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image_uint8, mode="L").save(path, compress_level=compression)


# %% [markdown]
"""
## Volume-level preprocessing pipeline

This function orchestrates the 3D MRI preprocessing before slice export.
"""


# %%
def preprocess_volume(
    volume: np.ndarray,
    spacing: Tuple[float, float, float],
    config: PreprocessingConfig,
    nifti_image: Optional[nib.Nifti1Image] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Run the full 3D preprocessing pipeline on a single MRI volume."""
    original_middle = volume[:, :, volume.shape[2] // 2].copy()

    # Step 1: clip extreme outliers while preserving anatomy.
    volume = clip_percentiles(volume, *config.percentile_clip)

    # Step 2: optional denoising. Small Gaussian smoothing can reduce scanner noise.
    if config.gaussian_sigma > 0:
        volume = gaussian_filter(volume, sigma=config.gaussian_sigma).astype(np.float32)

    # Step 3: skull stripping — HD-BET when available, simple mask as fallback.
    if config.apply_brain_mask:
        if HAS_HDBET and config.use_hdbet and nifti_image is not None:
            brain_mask = create_hdbet_brain_mask(nifti_image, config)
            # HD-BET mask is in the original image space; volume shape matches.
            if brain_mask.shape != volume.shape:
                brain_mask = resample_volume_to_spacing(
                    brain_mask.astype(np.float32), spacing, spacing, order=0
                ) > 0.5
        else:
            temp_volume = minmax_normalize(volume)
            brain_mask = create_simple_brain_mask(temp_volume)
    else:
        brain_mask = np.ones_like(volume, dtype=bool)
    defacing_mask = dilate_brain_mask(brain_mask, iterations=config.brain_mask_dilation_iters)

    # Step 4: zero out everything outside the tight brain mask to remove skull.
    # The dilated defacing_mask is only used for bounding-box cropping and
    # normalization guidance, not for the actual signal zeroing.
    if config.apply_brain_mask:
        volume = volume * brain_mask.astype(np.float32)

    # Step 5: resample to a common physical spacing.
    volume = resample_volume_to_spacing(volume, spacing, config.target_spacing, order=1)
    brain_mask = resample_volume_to_spacing(brain_mask.astype(np.float32), spacing, config.target_spacing, order=0) > 0.5
    defacing_mask = resample_volume_to_spacing(defacing_mask.astype(np.float32), spacing, config.target_spacing, order=0) > 0.5

    # Step 6: automatically crop around the brain region to reduce empty margins.
    if config.apply_center_crop:
        bbox = bounding_box_from_mask(defacing_mask, margin=config.crop_margin_voxels)
        volume = crop_volume(volume, bbox)
        brain_mask = crop_volume(brain_mask.astype(np.float32), bbox) > 0.5
        defacing_mask = crop_volume(defacing_mask.astype(np.float32), bbox) > 0.5

    # Step 7: normalize intensities in a medically sensible order.
    volume = zscore_normalize(volume, brain_mask)
    volume = minmax_normalize(volume, brain_mask)

    processed_middle = volume[:, :, volume.shape[2] // 2].copy()
    debug_images = {
        "original_middle": original_middle,
        "processed_middle": processed_middle,
        "brain_mask_middle": brain_mask[:, :, brain_mask.shape[2] // 2].astype(np.float32),
        "defacing_mask_middle": defacing_mask[:, :, defacing_mask.shape[2] // 2].astype(np.float32),
    }
    return volume.astype(np.float32), brain_mask.astype(bool), debug_images


# %% [markdown]
"""
## Visualization helpers

These plots are useful for checking whether the preprocessing is doing what you expect.
"""


# %%
def plot_middle_axial_slice(volume: np.ndarray, title: str) -> None:
    """Display the middle axial slice of a 3D volume."""
    middle = volume[:, :, volume.shape[2] // 2]
    plt.figure(figsize=(5, 5))
    plt.imshow(np.rot90(middle), cmap="gray")
    plt.title(title)
    plt.axis("off")
    plt.show()


def plot_preprocessing_preview(debug_images: Dict[str, np.ndarray], save_path: Optional[Path] = None) -> None:
    """Show a before/after preview for one sample subject."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    axes[0].imshow(np.rot90(debug_images["original_middle"]), cmap="gray")
    axes[0].set_title("Original middle axial slice")
    axes[0].axis("off")

    axes[1].imshow(np.rot90(debug_images["brain_mask_middle"]), cmap="gray")
    axes[1].set_title("Approximate brain mask")
    axes[1].axis("off")

    axes[2].imshow(np.rot90(debug_images["defacing_mask_middle"]), cmap="gray")
    axes[2].set_title("Dilated mask for de-facing")
    axes[2].axis("off")

    axes[3].imshow(np.rot90(debug_images["processed_middle"]), cmap="gray")
    axes[3].set_title("Processed middle axial slice")
    axes[3].axis("off")

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()


# %% [markdown]
"""
## Patient-level split logic

To prevent data leakage, splitting happens at the patient level instead of the slice level.
That means all slices from one subject stay in the same split.
"""


# %%
def stratified_patient_split(patient_to_label: Dict[str, str], config: PreprocessingConfig) -> Dict[str, str]:
    """Assign each patient to train, val, or test while grouping by label."""
    rng = random.Random(config.random_seed)
    label_to_patients: Dict[str, List[str]] = defaultdict(list)
    for patient_id, label_name in patient_to_label.items():
        label_to_patients[label_name].append(patient_id)

    split_lookup: Dict[str, str] = {}
    for label_name, patients in label_to_patients.items():
        rng.shuffle(patients)
        n = len(patients)
        n_train = int(round(n * config.train_ratio))
        n_val = int(round(n * config.val_ratio))

        # Guard against rounding issues and tiny classes.
        if n_train > n:
            n_train = n
        if n_train + n_val > n:
            n_val = max(0, n - n_train)
        n_test = n - n_train - n_val

        if n >= 3 and n_test == 0:
            if n_train > 1:
                n_train -= 1
                n_test += 1
            elif n_val > 1:
                n_val -= 1
                n_test += 1

        train_patients = patients[:n_train]
        val_patients = patients[n_train : n_train + n_val]
        test_patients = patients[n_train + n_val :]

        for patient_id in train_patients:
            split_lookup[patient_id] = "train"
        for patient_id in val_patients:
            split_lookup[patient_id] = "val"
        for patient_id in test_patients:
            split_lookup[patient_id] = "test"

    return split_lookup


# %% [markdown]
"""
## Main dataset processing

This is the core loop that scans the dataset, preprocesses one volume at a time,
exports PNG slices, and writes a CSV manifest for PyTorch.
"""


# %%
def process_dataset(config: PreprocessingConfig) -> Dict[str, object]:
    """Run the full dataset preprocessing pipeline and return summary statistics."""
    seed_everything(config.random_seed)
    ensure_output_dirs(config.output_root)

    label_lookup = load_label_lookup(config)
    paths = discover_nifti_files(config)
    if not paths:
        raise FileNotFoundError(
            f"No supported `.nii.gz` MRI files were found under {config.input_root}"
        )

    volume_records: List[Dict[str, str]] = []
    patient_to_label: Dict[str, str] = {}
    for path in paths:
        entities = extract_bids_entities(path)
        label_name = infer_label(path, entities, label_lookup, config)

        volume_records.append(
            {
                "path": str(path),
                "subject": entities["subject"],
                "session": entities["session"],
                "modality": entities["modality"],
                "patient_id": entities["patient_id"],
                "label": label_name,
            }
        )

        patient_to_label.setdefault(entities["patient_id"], label_name)

    split_lookup = stratified_patient_split(patient_to_label, config)
    t1_record_lookup = {
        (record["subject"], record["session"]): record
        for record in volume_records
        if record["modality"] == "T1w"
    }
    reference_cache: Dict[Tuple[str, str], Tuple[nib.Nifti1Image, Tuple[float, float, float]]] = {}

    skipped_files: List[str] = []
    preview_images: Optional[Dict[str, np.ndarray]] = None
    slice_counter = 0
    class_counter = Counter()
    metadata_csv_path = config.output_root / "metadata.csv"
    metadata_fieldnames = [
        "split",
        "label",
        "patient_id",
        "subject",
        "session",
        "modality",
        "slice_index",
        "source_nifti",
        "png_path",
    ]

    iterator: Iterable[Dict[str, str]]
    if tqdm is not None:
        iterator = tqdm(volume_records, desc="Processing MRI volumes")
    else:
        iterator = volume_records

    with metadata_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=metadata_fieldnames)
        writer.writeheader()

        for record in iterator:
            path = Path(record["path"])
            split_name = split_lookup.get(record["patient_id"], "train")
            label_name = record["label"]

            try:
                volume, spacing, image = safe_load_mri(path, allow_4d_first_volume=config.allow_4d_first_volume)

                session_key = (record["subject"], record["session"])
                if (
                    config.use_t1_as_reference
                    and record["modality"] != "T1w"
                    and session_key in t1_record_lookup
                ):
                    if session_key not in reference_cache:
                        t1_path = Path(t1_record_lookup[session_key]["path"])
                        _, t1_spacing, t1_image = safe_load_mri(
                            t1_path,
                            allow_4d_first_volume=config.allow_4d_first_volume,
                        )
                        reference_cache[session_key] = (t1_image, t1_spacing)
                    reference_image, _ = reference_cache[session_key]
                    volume, spacing, image = align_volume_to_reference(
                        moving_image=image,
                        reference_image=reference_image,
                        interpolation_order=1,
                    )

                print_volume_info(path, volume, spacing)
                processed_volume, _, debug_images = preprocess_volume(volume, spacing, config, nifti_image=image)
            except Exception as exc:
                skipped_files.append(f"{path} :: {exc}")
                print(f"[WARNING] Skipping {path} because: {exc}")
                continue

            if preview_images is None:
                preview_images = debug_images

            for slice_idx, axial_slice in extract_axial_slices(processed_volume):
                if config.remove_near_empty_slices:
                    if not is_slice_informative(
                        axial_slice,
                        min_fraction=config.min_foreground_fraction,
                        threshold=config.min_slice_nonzero_threshold,
                    ):
                        continue

                png_image = preprocess_slice(axial_slice, config)
                filename = (
                    f"{record['patient_id']}_{record['session']}_{record['modality']}_"
                    f"slice_{slice_idx:03d}.png"
                )
                save_path = config.output_root / split_name / label_name / filename
                save_png(png_image, save_path, compression=config.save_png_compression)

                writer.writerow(
                    {
                        "split": split_name,
                        "label": label_name,
                        "patient_id": record["patient_id"],
                        "subject": record["subject"],
                        "session": record["session"],
                        "modality": record["modality"],
                        "slice_index": str(slice_idx),
                        "source_nifti": str(path),
                        "png_path": str(save_path),
                    }
                )
                slice_counter += 1
                class_counter[label_name] += 1

    if preview_images is not None:
        preview_path = config.preview_figure_path or (config.output_root / "preprocessing_preview.png")
        plot_preprocessing_preview(preview_images, save_path=preview_path)

    stats = {
        "metadata_csv": str(metadata_csv_path),
        "num_patients": len(patient_to_label),
        "num_volumes_discovered": len(volume_records),
        "num_slices_generated": slice_counter,
        "class_distribution": dict(class_counter),
        "patient_distribution": dict(Counter(patient_to_label.values())),
        "skipped_files": skipped_files,
        "split_lookup": split_lookup,
    }
    return stats


# %% [markdown]
"""
## Statistics reporting

These summary statistics help verify that the pipeline created the dataset you expect.
"""


# %%
def print_dataset_statistics(stats: Dict[str, object]) -> None:
    """Pretty-print final processing statistics."""
    print("\n" + "=" * 80)
    print("FINAL DATASET STATISTICS")
    print("=" * 80)
    print(f"Metadata CSV       : {stats['metadata_csv']}")
    print(f"Number of patients : {stats['num_patients']}")
    print(f"Volumes discovered : {stats['num_volumes_discovered']}")
    print(f"Slices generated   : {stats['num_slices_generated']}")

    print("\nPatient class distribution:")
    patient_distribution = stats["patient_distribution"]
    for label_name, count in sorted(patient_distribution.items()):
        print(f"  {label_name:>12s} : {count}")

    print("\nSlice class distribution:")
    class_distribution = stats["class_distribution"]
    for label_name, count in sorted(class_distribution.items()):
        print(f"  {label_name:>12s} : {count}")

    skipped_files = stats["skipped_files"]
    print(f"\nSkipped files      : {len(skipped_files)}")
    if skipped_files:
        print("First few skipped examples:")
        for item in skipped_files[:10]:
            print(f"  - {item}")


# %% [markdown]
"""
## PyTorch dataset and dataloader integration

The processed PNG slices are now easy to feed into a standard 2D CNN.

Important note for epilepsy MRI:

- Avoid left-right flips unless you are absolutely sure laterality does not matter.
- Small affine perturbations are usually safer than aggressive augmentations.
"""


# %%
class ProcessedMRISliceDataset(Dataset):
    """PyTorch Dataset for PNG slices exported by this preprocessing pipeline."""

    def __init__(
        self,
        metadata_csv: Path | str,
        split: str,
        transform: Optional[transforms.Compose] = None,
        label_to_index: Optional[Dict[str, int]] = None,
    ) -> None:
        self.metadata_csv = Path(metadata_csv)
        self.split = split
        self.transform = transform

        if not self.metadata_csv.exists():
            raise FileNotFoundError(f"Metadata CSV not found: {self.metadata_csv}")

        with self.metadata_csv.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            self.records = [row for row in reader if row["split"] == split]

        if not self.records:
            warnings.warn(f"No records found for split='{split}' in {self.metadata_csv}")

        labels = sorted({row["label"] for row in self.records})
        self.label_to_index = label_to_index or {label: idx for idx, label in enumerate(labels)}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        row = self.records[index]
        image = Image.open(row["png_path"]).convert("L")
        if self.transform is not None:
            tensor = self.transform(image)
        else:
            tensor = transforms.ToTensor()(image)

        label_name = row["label"]
        label_idx = self.label_to_index[label_name]
        return tensor, label_idx, row


def build_slice_transforms(train: bool = True) -> transforms.Compose:
    """Create torchvision transforms for grayscale MRI slices."""
    transform_steps: List[object] = [
        transforms.Grayscale(num_output_channels=1),
    ]

    if train:
        transform_steps.extend(
            [
                # Small rotations and translations are often safer than flips for
                # neuroimaging tasks where hemisphere laterality may be informative.
                transforms.RandomAffine(
                    degrees=5,
                    translate=(0.02, 0.02),
                    scale=(0.98, 1.02),
                ),
            ]
        )

    transform_steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )
    return transforms.Compose(transform_steps)


def build_dataloaders(metadata_csv: Path | str, batch_size: int = 16, num_workers: int = 0) -> Dict[str, DataLoader]:
    """Build example PyTorch dataloaders for train / val / test."""
    metadata_csv = Path(metadata_csv)
    with metadata_csv.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        all_labels = sorted({row["label"] for row in reader})
    label_to_index = {label: idx for idx, label in enumerate(all_labels)}

    train_dataset = ProcessedMRISliceDataset(
        metadata_csv=metadata_csv,
        split="train",
        transform=build_slice_transforms(train=True),
        label_to_index=label_to_index,
    )

    val_dataset = ProcessedMRISliceDataset(
        metadata_csv=metadata_csv,
        split="val",
        transform=build_slice_transforms(train=False),
        label_to_index=label_to_index,
    )
    test_dataset = ProcessedMRISliceDataset(
        metadata_csv=metadata_csv,
        split="test",
        transform=build_slice_transforms(train=False),
        label_to_index=label_to_index,
    )

    dataloaders = {
        "train": DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        "val": DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        "test": DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers),
    }
    return dataloaders


# %% [markdown]
"""
## Optional TorchIO and MONAI examples

These examples show how you could later replace some of the manual preprocessing with
dedicated medical-imaging libraries.
"""


# %%
def print_optional_library_status() -> None:
    """Report whether HD-BET, TorchIO, and MONAI are installed."""
    print(f"HD-BET available : {HAS_HDBET}")
    print(f"TorchIO available: {HAS_TORCHIO}")
    print(f"MONAI available  : {HAS_MONAI}")


def example_optional_medical_transforms(config: PreprocessingConfig) -> None:
    """Print guidance on optional medical transforms."""
    print_optional_library_status()

    if HAS_TORCHIO:
        print("\nTorchIO example:")
        print(
            "  tio.Compose(["
            "tio.Resample((1, 1, 1)), "
            "tio.ZNormalization(), "
            "tio.CropOrPad((160, 192, 160))"
            "])"
        )

    if HAS_MONAI:
        print("\nMONAI example:")
        print(
            "  MonaiCompose(["
            "EnsureChannelFirst(channel_dim='no_channel'), "
            f"Spacing(pixdim={config.target_spacing}, mode='bilinear'), "
            "ScaleIntensityRangePercentiles(lower=1, upper=99, b_min=0.0, b_max=1.0, clip=True)"
            "])"
        )


# %% [markdown]
"""
## Example usage

Adjust `input_root` and `output_root` below to match your dataset. If you have labels
in a CSV file, point `labels_csv` to it.

Expected input structure:

```text
dataset/
├── sub-1/
│   └── ses-1/
│       ├── anat/
│       │   ├── sub-1_ses-1_T1w.nii.gz
│       │   └── sub-1_ses-1_FLAIR.nii.gz
│       └── dwi/
└── sub-2/
```
"""


# %%
def run_example_pipeline() -> Dict[str, object]:
    """Example entry point for notebook-style execution."""
    config = PreprocessingConfig(
        input_root=Path("dataset"),
        output_root=Path("processed"),
        allowed_modalities=("T1w", "FLAIR"),
        anat_only=True,
        target_spacing=(1.0, 1.0, 1.0),
        target_size=(224, 224),
        percentile_clip=(1.0, 99.0),
        gaussian_sigma=0.5,
        apply_histogram_equalization=False,
        apply_brain_mask=True,
        apply_center_crop=True,
        labels_csv=None,  # Replace with a CSV path if available.
    )

    stats = process_dataset(config)
    print_dataset_statistics(stats)

    dataloaders = build_dataloaders(stats["metadata_csv"], batch_size=8, num_workers=0)
    batch = next(iter(dataloaders["train"]), None)
    if batch is not None:
        images, labels, rows = batch
        print("\nPyTorch batch example")
        print(f"  images.shape = {tuple(images.shape)}")
        print(f"  labels.shape = {tuple(labels.shape)}")
        print(f"  first label  = {int(labels[0]) if len(labels) > 0 else 'n/a'}")
        print(f"  first file   = {rows['png_path'][0] if len(rows['png_path']) > 0 else 'n/a'}")

    example_optional_medical_transforms(config)
    return stats


# %% [markdown]
"""
## Recommendations for improving epilepsy detection performance

1. Use patient-level splitting only.
2. Keep modality information:
   - train on T1w only
   - train on FLAIR only
   - or stack / fuse both later
3. Consider hippocampal or temporal-lobe-focused cropping if the clinical target is
   temporal lobe epilepsy.
4. Try class balancing:
   - weighted loss
   - balanced sampler
   - focal loss
5. Use metadata carefully:
   - age
   - sex
   - scanner site
   - acquisition protocol
6. Compare raw whole-brain slices against ROI-based slices.
7. Use stronger skull stripping and bias-field correction if available.
8. Audit leakage carefully when multiple sessions exist for the same subject.
9. Track performance separately for T1w and FLAIR because lesion visibility differs.
10. Use external validation if your dataset comes from more than one scanner or site.
"""

# %% [markdown]
"""
## Suggestions for moving later to 3D CNNs

When you outgrow 2D CNNs, the next natural steps are:

1. 2.5D models:
   - stack neighboring axial slices as 3 channels
   - cheaper than full 3D but uses more context than single slices
2. 3D patch-based CNNs:
   - useful when lesions are localized
   - much lighter than full-volume 3D models
3. Full 3D CNNs:
   - keep spatial context across all three dimensions
   - need more VRAM and stronger regularization
4. MONAI / TorchIO pipelines:
   - better for patch sampling
   - better for 3D augmentations
   - strong support for spacing-aware transforms

For a 3D migration, the most important changes are:

- save preprocessed volumes, not only PNG slices
- keep affine and voxel spacing metadata
- consider patch extraction around temporal lobe or lesion candidates
- increase GPU memory budget and batch-size strategy
"""


# %%
def build_argparser():
    """Create a CLI so the notebook-style file can also run as a script."""
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess 3D brain MRI volumes into 2D axial PNG slices.")
    parser.add_argument("--input-root", type=Path, required=True, help="Root dataset directory.")
    parser.add_argument("--output-root", type=Path, default=Path("processed"), help="Output directory for PNG slices.")
    parser.add_argument("--labels-csv", type=Path, default=None, help="Optional CSV containing subject/session labels.")
    parser.add_argument("--max-files", type=int, default=None, help="Optional cap on number of MRI files to process.")
    parser.add_argument(
        "--modalities",
        nargs="+",
        default=["T1w", "FLAIR"],
        help="BIDS modalities to keep, e.g. T1w FLAIR.",
    )
    parser.add_argument(
        "--target-spacing",
        nargs=3,
        type=float,
        default=(1.0, 1.0, 1.0),
        metavar=("SX", "SY", "SZ"),
        help="Target voxel spacing in millimeters.",
    )
    parser.add_argument(
        "--target-size",
        nargs=2,
        type=int,
        default=(224, 224),
        metavar=("H", "W"),
        help="Final 2D CNN slice size.",
    )
    parser.add_argument("--hist-eq", action="store_true", help="Apply histogram equalization to slices.")
    parser.add_argument("--gaussian-sigma", type=float, default=0.5, help="Gaussian denoising sigma.")
    parser.add_argument("--allow-4d-first-volume", action="store_true", help="Use the first frame of 4D NIfTI files.")
    parser.add_argument("--disable-brain-mask", action="store_true", help="Turn off approximate skull stripping.")
    parser.add_argument("--disable-center-crop", action="store_true", help="Turn off brain-region cropping.")
    parser.add_argument(
        "--include-non-anat",
        action="store_true",
        help="Also scan non-anat folders. By default the pipeline focuses on structural anat volumes.",
    )
    return parser


def main() -> None:
    """Command-line entry point."""
    parser = build_argparser()
    args = parser.parse_args()

    config = PreprocessingConfig(
        input_root=args.input_root,
        output_root=args.output_root,
        labels_csv=args.labels_csv,
        max_files=args.max_files,
        allowed_modalities=tuple(args.modalities),
        target_spacing=tuple(args.target_spacing),
        target_size=tuple(args.target_size),
        apply_histogram_equalization=args.hist_eq,
        gaussian_sigma=args.gaussian_sigma,
        allow_4d_first_volume=args.allow_4d_first_volume,
        apply_brain_mask=not args.disable_brain_mask,
        apply_center_crop=not args.disable_center_crop,
        anat_only=not args.include_non_anat,
    )

    stats = process_dataset(config)
    print_dataset_statistics(stats)


if __name__ == "__main__":
    main()
