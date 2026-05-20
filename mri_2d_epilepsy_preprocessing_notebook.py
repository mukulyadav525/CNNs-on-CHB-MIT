"""
Minimal 3D MRI to 2D slice preprocessing for epilepsy experiments.

The script keeps the MRI-specific parts that are worth keeping:

- BIDS-like discovery of T1w / FLAIR NIfTI files
- patient-level train / val / test split
- canonical orientation before slicing
- HD-BET skull stripping when installed, with a simple fallback mask
- percentile clipping before normalization
- z-score normalization using brain voxels only
- optional resampling to a common voxel spacing
- brain crop, blank-slice removal, PNG export, and metadata.csv

Example:

python3 mri_2d_epilepsy_preprocessing_notebook.py \
  --input-root /Users/dakshsingh/IP/data1/raw_data \
  --output-root /Users/dakshsingh/IP/processed
"""

from __future__ import annotations

import argparse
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

import nibabel as nib
import numpy as np
from PIL import Image
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_fill_holes,
    binary_opening,
    label as connected_components,
    zoom,
)

try:
    from HD_BET.run import run_hd_bet

    HAS_HDBET = True
except ImportError:
    try:
        from hd_bet import run_hd_bet

        HAS_HDBET = True
    except ImportError:
        run_hd_bet = None
        HAS_HDBET = False

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


@dataclass
class Config:
    input_root: Path
    output_root: Path = Path("processed")
    labels_csv: Optional[Path] = None

    modalities: Tuple[str, ...] = ("T1w", "FLAIR")
    anat_only: bool = True
    max_files: Optional[int] = None
    allow_4d_first_volume: bool = False

    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    target_size: Tuple[int, int] = (224, 224)  # height, width
    percentile_clip: Tuple[float, float] = (1.0, 99.0)
    z_clip: float = 3.0

    use_hdbet: bool = True
    hdbet_device: str = "cpu"
    hdbet_mode: str = "fast"
    hdbet_tta: bool = False

    crop_margin: int = 5
    min_mask_fraction_per_slice: float = 0.01

    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42

    known_class_names: Tuple[str, ...] = (
        "epilepsy",
        "control",
        "healthy",
        "normal",
        "patient",
        "case",
    )

    def __post_init__(self) -> None:
        split_total = self.train_ratio + self.val_ratio + self.test_ratio
        if not math.isclose(split_total, 1.0, abs_tol=1e-6):
            raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def discover_niftis(config: Config) -> List[Path]:
    if not config.input_root.exists():
        raise FileNotFoundError(f"Input root does not exist: {config.input_root}")

    paths: List[Path] = []
    for path in sorted(config.input_root.rglob("*.nii.gz")):
        if config.anat_only and "anat" not in path.parts:
            continue
        if not any(path.name.endswith(f"_{modality}.nii.gz") for modality in config.modalities):
            continue

        paths.append(path)
        if config.max_files is not None and len(paths) >= config.max_files:
            break

    if not paths:
        raise FileNotFoundError(f"No matching NIfTI files found under {config.input_root}")
    return paths


def bids_entities(path: Path) -> Dict[str, str]:
    subject = next((part for part in path.parts if part.startswith("sub-")), "sub-unknown")
    session = next((part for part in path.parts if part.startswith("ses-")), "ses-unknown")
    modality = next(
        (modality for modality in ("T1w", "FLAIR") if path.name.endswith(f"_{modality}.nii.gz")),
        "unknown",
    )

    digits = "".join(char for char in subject.replace("sub-", "") if char.isdigit())
    patient_id = f"patient{int(digits):03d}" if digits else subject.replace("sub-", "")

    return {
        "subject": subject,
        "session": session,
        "modality": modality,
        "patient_id": patient_id,
    }


def load_labels(config: Config) -> Dict[Tuple[str, str], str]:
    if config.labels_csv is None:
        return {}

    labels_csv = Path(config.labels_csv)
    if not labels_csv.exists():
        raise FileNotFoundError(f"Labels CSV does not exist: {labels_csv}")

    lookup: Dict[Tuple[str, str], str] = {}
    with labels_csv.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            subject = str(row.get("subject", "")).strip()
            session = str(row.get("session", "")).strip() or "ses-unknown"
            label = str(row.get("label", "")).strip()

            if not subject or not label:
                continue
            if not subject.startswith("sub-"):
                subject = f"sub-{subject}"
            if not session.startswith("ses-"):
                session = f"ses-{session}"

            lookup[(subject, session)] = label
    return lookup


def infer_label(path: Path, entities: Dict[str, str], labels: Dict[Tuple[str, str], str], config: Config) -> str:
    label = labels.get((entities["subject"], entities["session"]))
    if label is not None:
        return label

    path_parts = {part.lower() for part in path.parts}
    for class_name in config.known_class_names:
        if class_name.lower() in path_parts:
            return class_name.lower()

    return "unknown"


def load_mri(path: Path, allow_4d_first_volume: bool) -> Tuple[np.ndarray, Tuple[float, float, float], nib.Nifti1Image]:
    image = nib.as_closest_canonical(nib.load(str(path)))
    volume = np.asarray(image.get_fdata(dtype=np.float32))
    volume = np.nan_to_num(volume, nan=0.0, posinf=0.0, neginf=0.0)

    if volume.ndim == 4:
        if not allow_4d_first_volume:
            raise ValueError("4D volume found. Use --allow-4d-first-volume only if this is intentional.")
        volume = volume[..., 0]

    volume = np.squeeze(volume)
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D MRI volume, got shape {volume.shape}")
    if nonzero_signal(volume).size == 0:
        raise ValueError("Volume contains no usable nonzero signal")

    spacing = tuple(float(value) for value in image.header.get_zooms()[:3])
    return volume.astype(np.float32), spacing, image


def nonzero_signal(volume: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    values = volume if mask is None else volume[mask > 0]
    values = values[np.isfinite(values)]
    signal = values[np.abs(values) > 1e-8]
    return signal if signal.size else values


def clip_percentiles(volume: np.ndarray, percentiles: Tuple[float, float]) -> np.ndarray:
    signal = nonzero_signal(volume)
    if signal.size == 0:
        return np.zeros_like(volume, dtype=np.float32)

    low, high = np.percentile(signal, percentiles)
    if math.isclose(float(low), float(high)):
        return np.zeros_like(volume, dtype=np.float32)
    return np.clip(volume, low, high).astype(np.float32)


def minmax_for_mask(volume: np.ndarray) -> np.ndarray:
    signal = nonzero_signal(volume)
    if signal.size == 0:
        return np.zeros_like(volume, dtype=np.float32)

    low, high = float(signal.min()), float(signal.max())
    if math.isclose(low, high):
        return np.zeros_like(volume, dtype=np.float32)
    return np.clip((volume - low) / (high - low), 0.0, 1.0).astype(np.float32)


def simple_brain_mask(volume_01: np.ndarray) -> np.ndarray:
    signal = nonzero_signal(volume_01)
    if signal.size == 0:
        return np.zeros_like(volume_01, dtype=bool)

    threshold = max(float(np.percentile(signal, 40)), 0.20)
    mask = volume_01 > threshold
    structure = np.ones((3, 3, 3), dtype=bool)

    mask = binary_opening(mask, structure=structure, iterations=2)
    mask = binary_fill_holes(mask)

    labeled, count = connected_components(mask)
    if count == 0:
        return np.zeros_like(volume_01, dtype=bool)

    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    mask = labeled == int(np.argmax(sizes))
    mask = binary_dilation(mask, structure=structure, iterations=2)
    mask = binary_closing(mask, structure=structure)
    mask = binary_fill_holes(mask)
    return mask.astype(bool)


def hdbet_brain_mask(image: nib.Nifti1Image, config: Config) -> np.ndarray:
    if run_hd_bet is None:
        raise RuntimeError("HD-BET is not importable")

    tmpdir = Path(tempfile.mkdtemp(prefix="hdbet_"))
    try:
        input_path = tmpdir / "input.nii.gz"
        output_path = tmpdir / "brain.nii.gz"
        nib.save(image, str(input_path))

        run_hd_bet(
            [str(input_path)],
            [str(output_path)],
            mode=config.hdbet_mode,
            device=config.hdbet_device,
            do_tta=config.hdbet_tta,
            keep_mask=True,
            overwrite_existing=True,
        )

        mask_paths = sorted(tmpdir.glob("*mask*.nii.gz"))
        if not mask_paths:
            raise FileNotFoundError("HD-BET did not write a mask file")

        mask_image = nib.as_closest_canonical(nib.load(str(mask_paths[0])))
        return np.asarray(mask_image.get_fdata(dtype=np.float32)) > 0.5
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def make_brain_mask(volume: np.ndarray, image: nib.Nifti1Image, config: Config) -> np.ndarray:
    if config.use_hdbet and HAS_HDBET:
        try:
            mask = hdbet_brain_mask(image, config)
            if mask.shape == volume.shape:
                return mask.astype(bool)
            warnings.warn(f"HD-BET mask shape {mask.shape} does not match volume shape {volume.shape}; using fallback.")
        except Exception as exc:
            warnings.warn(f"HD-BET failed ({exc}); using fallback brain mask.")

    return simple_brain_mask(minmax_for_mask(volume))


def resample_to_spacing(
    volume: np.ndarray,
    current_spacing: Tuple[float, float, float],
    target_spacing: Tuple[float, float, float],
    order: int,
) -> np.ndarray:
    if all(math.isclose(a, b, abs_tol=1e-4) for a, b in zip(current_spacing, target_spacing)):
        return volume.astype(np.float32)

    zoom_factors = tuple(current / target for current, target in zip(current_spacing, target_spacing))
    return zoom(volume, zoom=zoom_factors, order=order).astype(np.float32)


def brain_bbox(mask: np.ndarray, margin: int) -> Optional[Tuple[slice, slice, slice]]:
    coords = np.argwhere(mask)
    if coords.size == 0:
        return None

    lower = np.maximum(coords.min(axis=0) - margin, 0)
    upper = np.minimum(coords.max(axis=0) + margin + 1, np.array(mask.shape))
    return tuple(slice(int(lower[axis]), int(upper[axis])) for axis in range(3))  # type: ignore[return-value]


def crop_to_bbox(volume: np.ndarray, bbox: Optional[Tuple[slice, slice, slice]]) -> np.ndarray:
    return volume if bbox is None else volume[bbox]


def zscore_brain(volume: np.ndarray, mask: np.ndarray) -> np.ndarray:
    signal = nonzero_signal(volume, mask)
    if signal.size == 0:
        return np.zeros_like(volume, dtype=np.float32)

    mean = float(signal.mean())
    std = float(signal.std())
    if std < 1e-8:
        return np.zeros_like(volume, dtype=np.float32)

    z_volume = (volume - mean) / std
    z_volume[~mask.astype(bool)] = 0.0
    return z_volume.astype(np.float32)


def preprocess_volume(
    volume: np.ndarray,
    spacing: Tuple[float, float, float],
    image: nib.Nifti1Image,
    config: Config,
) -> Tuple[np.ndarray, np.ndarray]:
    volume = clip_percentiles(volume, config.percentile_clip)
    mask = make_brain_mask(volume, image, config)

    volume = volume * mask.astype(np.float32)
    volume = resample_to_spacing(volume, spacing, config.target_spacing, order=1)
    mask = resample_to_spacing(mask.astype(np.float32), spacing, config.target_spacing, order=0) > 0.5

    bbox = brain_bbox(mask, config.crop_margin)
    volume = crop_to_bbox(volume, bbox)
    mask = crop_to_bbox(mask, bbox).astype(bool)

    return zscore_brain(volume, mask), mask


def iter_axial_slices(volume: np.ndarray, mask: np.ndarray) -> Iterator[Tuple[int, np.ndarray, np.ndarray]]:
    for index in range(volume.shape[2]):
        yield index, volume[:, :, index], mask[:, :, index]


def informative_slice(mask_slice: np.ndarray, min_fraction: float) -> bool:
    return float(mask_slice.mean()) >= min_fraction


def z_slice_to_png(slice_z: np.ndarray, mask_slice: np.ndarray, config: Config) -> Image.Image:
    clipped = np.clip(slice_z, -config.z_clip, config.z_clip)
    scaled = (clipped + config.z_clip) / (2.0 * config.z_clip)
    scaled = scaled * mask_slice.astype(np.float32)
    uint8 = np.round(scaled * 255.0).astype(np.uint8)

    image = Image.fromarray(uint8, mode="L")
    width, height = config.target_size[1], config.target_size[0]
    return image.resize((width, height), resample=Image.Resampling.BILINEAR)


def split_patients(patient_to_label: Dict[str, str], config: Config) -> Dict[str, str]:
    rng = random.Random(config.random_seed)
    label_to_patients: Dict[str, List[str]] = defaultdict(list)
    for patient_id, label in patient_to_label.items():
        label_to_patients[label].append(patient_id)

    split_lookup: Dict[str, str] = {}
    for label, patients in label_to_patients.items():
        rng.shuffle(patients)
        n_total = len(patients)
        n_train = int(round(n_total * config.train_ratio))
        n_val = int(round(n_total * config.val_ratio))

        if n_train + n_val > n_total:
            n_val = max(0, n_total - n_train)
        if n_total >= 3 and n_total - n_train - n_val == 0:
            n_train = max(1, n_train - 1)

        for patient_id in patients[:n_train]:
            split_lookup[patient_id] = "train"
        for patient_id in patients[n_train : n_train + n_val]:
            split_lookup[patient_id] = "val"
        for patient_id in patients[n_train + n_val :]:
            split_lookup[patient_id] = "test"

    return split_lookup


def build_records(config: Config) -> Tuple[List[Dict[str, str]], Dict[str, str]]:
    labels = load_labels(config)
    records: List[Dict[str, str]] = []
    patient_to_label: Dict[str, str] = {}

    for path in discover_niftis(config):
        entities = bids_entities(path)
        label = infer_label(path, entities, labels, config)
        record = {
            "path": str(path),
            "subject": entities["subject"],
            "session": entities["session"],
            "modality": entities["modality"],
            "patient_id": entities["patient_id"],
            "label": label,
        }
        records.append(record)
        patient_to_label.setdefault(entities["patient_id"], label)

    return records, patient_to_label


def process_dataset(config: Config) -> Dict[str, object]:
    seed_everything(config.random_seed)
    config.output_root.mkdir(parents=True, exist_ok=True)

    if config.use_hdbet and not HAS_HDBET:
        warnings.warn("HD-BET is not installed; using the simple fallback brain mask.")

    records, patient_to_label = build_records(config)
    split_lookup = split_patients(patient_to_label, config)

    metadata_path = config.output_root / "metadata.csv"
    fieldnames = [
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

    skipped: List[str] = []
    slice_count = 0
    slice_labels = Counter()

    iterator: Iterable[Dict[str, str]] = tqdm(records, desc="Preprocessing MRI") if tqdm else records
    with metadata_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for record in iterator:
            path = Path(record["path"])
            split = split_lookup.get(record["patient_id"], "train")

            try:
                volume, spacing, image = load_mri(path, config.allow_4d_first_volume)
                z_volume, brain_mask = preprocess_volume(volume, spacing, image, config)
            except Exception as exc:
                skipped.append(f"{path} :: {exc}")
                print(f"[skip] {path}: {exc}")
                continue

            for slice_index, slice_z, mask_slice in iter_axial_slices(z_volume, brain_mask):
                if not informative_slice(mask_slice, config.min_mask_fraction_per_slice):
                    continue

                filename = (
                    f"{record['patient_id']}_{record['session']}_{record['modality']}"
                    f"_slice_{slice_index:03d}.png"
                )
                save_path = config.output_root / split / record["label"] / filename
                save_path.parent.mkdir(parents=True, exist_ok=True)
                z_slice_to_png(slice_z, mask_slice, config).save(save_path, compress_level=3)

                writer.writerow(
                    {
                        "split": split,
                        "label": record["label"],
                        "patient_id": record["patient_id"],
                        "subject": record["subject"],
                        "session": record["session"],
                        "modality": record["modality"],
                        "slice_index": slice_index,
                        "source_nifti": str(path),
                        "png_path": str(save_path),
                    }
                )
                slice_count += 1
                slice_labels[record["label"]] += 1

    return {
        "metadata_csv": str(metadata_path),
        "patients": len(patient_to_label),
        "volumes": len(records),
        "slices": slice_count,
        "patient_labels": dict(Counter(patient_to_label.values())),
        "slice_labels": dict(slice_labels),
        "skipped": skipped,
    }


def print_summary(stats: Dict[str, object]) -> None:
    print("\nDone")
    print(f"  Metadata CSV : {stats['metadata_csv']}")
    print(f"  Patients     : {stats['patients']}")
    print(f"  Volumes      : {stats['volumes']}")
    print(f"  Slices       : {stats['slices']}")

    print("\nPatient labels:")
    for label, count in sorted(stats["patient_labels"].items()):
        print(f"  {label}: {count}")

    print("\nSlice labels:")
    for label, count in sorted(stats["slice_labels"].items()):
        print(f"  {label}: {count}")

    skipped = stats["skipped"]
    print(f"\nSkipped files: {len(skipped)}")
    for item in skipped[:10]:
        print(f"  - {item}")


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Preprocess 3D brain MRI into 2D axial PNG slices.")
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("processed"))
    parser.add_argument("--labels-csv", type=Path, default=None)
    parser.add_argument("--modalities", nargs="+", default=["T1w", "FLAIR"])
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--include-non-anat", action="store_true")
    parser.add_argument("--allow-4d-first-volume", action="store_true")

    parser.add_argument("--target-spacing", nargs=3, type=float, default=(1.0, 1.0, 1.0))
    parser.add_argument("--target-size", nargs=2, type=int, default=(224, 224), metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--percentile-clip", nargs=2, type=float, default=(1.0, 99.0))
    parser.add_argument("--z-clip", type=float, default=3.0)
    parser.add_argument("--crop-margin", type=int, default=5)
    parser.add_argument("--min-mask-fraction-per-slice", type=float, default=0.01)

    parser.add_argument("--disable-hdbet", action="store_true")
    parser.add_argument("--hdbet-device", default="cpu")
    parser.add_argument("--hdbet-mode", default="fast", choices=["fast", "accurate"])
    parser.add_argument("--hdbet-tta", action="store_true")

    args = parser.parse_args()
    return Config(
        input_root=args.input_root,
        output_root=args.output_root,
        labels_csv=args.labels_csv,
        modalities=tuple(args.modalities),
        anat_only=not args.include_non_anat,
        max_files=args.max_files,
        allow_4d_first_volume=args.allow_4d_first_volume,
        target_spacing=tuple(args.target_spacing),
        target_size=tuple(args.target_size),
        percentile_clip=tuple(args.percentile_clip),
        z_clip=args.z_clip,
        crop_margin=args.crop_margin,
        min_mask_fraction_per_slice=args.min_mask_fraction_per_slice,
        use_hdbet=not args.disable_hdbet,
        hdbet_device=args.hdbet_device,
        hdbet_mode=args.hdbet_mode,
        hdbet_tta=args.hdbet_tta,
    )


def main() -> None:
    stats = process_dataset(parse_args())
    print_summary(stats)


if __name__ == "__main__":
    main()
