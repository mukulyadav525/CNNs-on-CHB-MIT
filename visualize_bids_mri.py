#!/usr/bin/env python3
"""General visualizer for the epilepsy FCD BIDS MRI dataset (ds004199).

Modes:
  nifti (default) — 3-plane slice viewer with optional resection mask overlay
  png             — browser for processed 2D PNG slices from metadata.csv

Examples:
  python3 visualize_bids_mri.py githubs/ds004199 --list
  python3 visualize_bids_mri.py githubs/ds004199 --subject 00058 --mask-dir data1/masks
  python3 visualize_bids_mri.py githubs/ds004199 --mode png --processed-dir processed
  python3 visualize_bids_mri.py githubs/ds004199 --mode png --processed-dir processed --subject 00058 --modality FLAIR
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.widgets import Button, Slider


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Visualize the epilepsy FCD BIDS MRI dataset (T1w, FLAIR, masks, PNGs)."
    )
    p.add_argument("bids_root", type=Path, help="BIDS dataset root (or any directory with NIfTI files).")
    p.add_argument("--subject", help="Subject label, e.g. '00058' or 'sub-00058'.")
    p.add_argument("--modality", choices=("T1w", "FLAIR"), help="Filter by modality.")
    p.add_argument("--index", type=int, help="Zero-based index when multiple files match.")
    p.add_argument("--list", action="store_true", help="List matching files and exit.")
    p.add_argument("--mask-dir", type=Path, help="Directory containing resection mask NIfTIs.")
    p.add_argument("--processed-dir", type=Path, help="Processed PNG slices directory (required for --mode png).")
    p.add_argument("--mode", choices=("nifti", "png"), default="nifti",
                   help="Viewer mode: 'nifti' (3-plane viewer) or 'png' (slice browser).")
    p.add_argument("--cmap", default="gray", help="Matplotlib colormap for NIfTI display (default: gray).")
    p.add_argument("--participants", type=Path,
                   help="participants.tsv path (auto-detected when inside bids_root).")
    return p.parse_args()


# ---------------------------------------------------------------------------
# BIDS helpers
# ---------------------------------------------------------------------------

def normalize_subject(label: str | None) -> str | None:
    if not label:
        return None
    return label if label.startswith("sub-") else f"sub-{label}"


def infer_modality(path: Path) -> str:
    name = path.name
    if "_T1w." in name:
        return "T1w"
    if "_FLAIR." in name:
        return "FLAIR"
    return "unknown"


def subject_from_path(path: Path) -> str | None:
    return next((p for p in path.parts if p.startswith("sub-")), None)


def discover_bids_files(
    bids_root: Path,
    modality: str | None = None,
    subject: str | None = None,
) -> list[Path]:
    """Find NIfTI files inside anat/ folders, handling acq- and other BIDS entities."""
    norm_sub = normalize_subject(subject)
    matches: list[Path] = []
    for path in bids_root.rglob("*.nii.gz"):
        if "anat" not in path.parts:
            continue
        if modality and f"_{modality}." not in path.name:
            continue
        if norm_sub and norm_sub not in path.parts and not path.name.startswith(norm_sub):
            continue
        matches.append(path)
    return sorted(set(matches))


def print_matches(paths: list[Path]) -> None:
    for i, p in enumerate(paths):
        print(f"[{i}]  {infer_modality(p):<7}  {p}")


def choose_scan(paths: list[Path], requested_index: int | None) -> Path:
    if not paths:
        raise FileNotFoundError("No NIfTI files found for the given filters.")
    if requested_index is not None:
        if not 0 <= requested_index < len(paths):
            raise IndexError(f"Index {requested_index} out of range ({len(paths)} files found).")
        return paths[requested_index]
    if len(paths) == 1:
        return paths[0]
    print("Multiple files found:")
    print_matches(paths)
    try:
        idx = int(input("Enter index to open: ").strip())
    except ValueError as exc:
        raise ValueError("Enter a valid integer index.") from exc
    if not 0 <= idx < len(paths):
        raise IndexError(f"Index {idx} out of range.")
    return paths[idx]


# ---------------------------------------------------------------------------
# Participant metadata
# ---------------------------------------------------------------------------

def find_participants_tsv(bids_root: Path, hint: Path | None) -> Path | None:
    if hint and hint.exists():
        return hint
    candidate = bids_root / "participants.tsv"
    return candidate if candidate.exists() else None


def load_participants(tsv_path: Path) -> dict[str, dict]:
    with open(tsv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter="\t")
        return {row["participant_id"].strip(): row for row in reader if row.get("participant_id")}


def format_metadata(meta: dict) -> str:
    fields = [
        ("Group",         "group"),
        ("Sex",           "sex"),
        ("Age at scan",   "age_scan"),
        ("Onset (yrs)",   "age_epilepsyonset"),
        ("MRI diagnosis", "mri_diagnosis"),
        ("Hemisphere",    "hemisphere"),
        ("Lobe",          "lobe"),
        ("Histopath.",    "histopathology"),
        ("1-yr outcome",  "1year_outcome"),
        ("Latest outc.",  "latest_outcome"),
        ("Split",         "split"),
    ]
    lines = [f"{lbl}: {meta.get(key, 'n/a')}" for lbl, key in fields
             if meta.get(key, "n/a").strip() not in ("", "n/a")]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Mask loading
# ---------------------------------------------------------------------------

def find_mask(subject: str, mask_dir: Path) -> Path | None:
    """Find a resection mask NIfTI for *subject*, tolerating zero-padding mismatches."""
    for path in mask_dir.rglob("*resection*.nii.gz"):
        if subject in path.parts or subject in path.name:
            return path
    # ds004199 uses sub-XXXXX (5-digit); masks use sub-N (no padding) — try stripping zeros
    bare = subject.replace("sub-", "").lstrip("0") or "0"
    short_sub = f"sub-{bare}"
    for path in mask_dir.rglob("*resection*.nii.gz"):
        if short_sub in path.parts or short_sub in path.name:
            return path
    return None


# ---------------------------------------------------------------------------
# Volume utilities
# ---------------------------------------------------------------------------

def extract_volume(image: nib.Nifti1Image) -> np.ndarray:
    vol = np.asarray(image.get_fdata(dtype=np.float32))
    vol = np.squeeze(vol)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume after squeezing; got shape {vol.shape}.")
    return vol


def display_limits(vol: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanpercentile(vol, [1, 99])
    if np.isclose(lo, hi):
        lo, hi = float(np.nanmin(vol)), float(np.nanmax(vol))
    return float(lo), float(hi)


def axial(vol: np.ndarray, i: int) -> np.ndarray:
    return np.rot90(vol[:, :, i])

def coronal(vol: np.ndarray, i: int) -> np.ndarray:
    return np.rot90(vol[:, i, :])

def sagittal(vol: np.ndarray, i: int) -> np.ndarray:
    return np.rot90(vol[i, :, :])


# ---------------------------------------------------------------------------
# NIfTI viewer
# ---------------------------------------------------------------------------

def visualize_volume(
    volume: np.ndarray,
    title: str,
    cmap: str = "gray",
    mask: np.ndarray | None = None,
    metadata_text: str = "",
) -> None:
    """3-plane slice viewer with optional semi-transparent mask overlay and metadata panel."""
    i_ax  = volume.shape[2] // 2
    i_cor = volume.shape[1] // 2
    i_sag = volume.shape[0] // 2
    vmin, vmax = display_limits(volume)

    has_meta = bool(metadata_text.strip())
    ncols = 4 if has_meta else 3
    fig, axes = plt.subplots(1, ncols, figsize=(20 if has_meta else 15, 6))
    plt.subplots_adjust(bottom=0.22, wspace=0.08)
    fig.suptitle(title, fontsize=11)

    view_ax = axes[:3]
    imgs = [
        view_ax[0].imshow(axial(volume, i_ax),   cmap=cmap, origin="lower", vmin=vmin, vmax=vmax),
        view_ax[1].imshow(coronal(volume, i_cor), cmap=cmap, origin="lower", vmin=vmin, vmax=vmax),
        view_ax[2].imshow(sagittal(volume, i_sag),cmap=cmap, origin="lower", vmin=vmin, vmax=vmax),
    ]

    mask_imgs = []
    if mask is not None:
        def _mask_slice(fn, i):
            sl = fn(mask, i)
            return np.ma.masked_where(sl == 0, sl)
        mk = dict(cmap="Reds", origin="lower", alpha=0.5, vmin=0, vmax=1)
        mask_imgs = [
            view_ax[0].imshow(_mask_slice(axial,   i_ax),  **mk),
            view_ax[1].imshow(_mask_slice(coronal,  i_cor), **mk),
            view_ax[2].imshow(_mask_slice(sagittal, i_sag), **mk),
        ]

    labels = ["Axial (z)", "Coronal (y)", "Sagittal (x)"]
    indices = [i_ax, i_cor, i_sag]
    for ax, lbl, idx in zip(view_ax, labels, indices):
        ax.set_title(f"{lbl}={idx}")
        ax.axis("off")

    if has_meta:
        axes[3].axis("off")
        axes[3].set_title("Participant Info")
        axes[3].text(0.05, 0.95, metadata_text, transform=axes[3].transAxes,
                     fontsize=9, va="top", family="monospace",
                     bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.4))

    sl_width = 0.55 if has_meta else 0.70
    sl_ax  = Slider(fig.add_axes([0.15, 0.14, sl_width, 0.03]), "Axial",    0, volume.shape[2]-1, valinit=i_ax,  valstep=1)
    sl_cor = Slider(fig.add_axes([0.15, 0.09, sl_width, 0.03]), "Coronal",  0, volume.shape[1]-1, valinit=i_cor, valstep=1)
    sl_sag = Slider(fig.add_axes([0.15, 0.04, sl_width, 0.03]), "Sagittal", 0, volume.shape[0]-1, valinit=i_sag, valstep=1)

    def update(_: float) -> None:
        ia, ic, is_ = int(sl_ax.val), int(sl_cor.val), int(sl_sag.val)
        imgs[0].set_data(axial(volume, ia))
        imgs[1].set_data(coronal(volume, ic))
        imgs[2].set_data(sagittal(volume, is_))
        view_ax[0].set_title(f"Axial (z)={ia}")
        view_ax[1].set_title(f"Coronal (y)={ic}")
        view_ax[2].set_title(f"Sagittal (x)={is_}")
        if mask is not None:
            mask_imgs[0].set_data(np.ma.masked_where(axial(mask, ia)    == 0, axial(mask, ia)))
            mask_imgs[1].set_data(np.ma.masked_where(coronal(mask, ic)   == 0, coronal(mask, ic)))
            mask_imgs[2].set_data(np.ma.masked_where(sagittal(mask, is_) == 0, sagittal(mask, is_)))
        fig.canvas.draw_idle()

    sl_ax.on_changed(update)
    sl_cor.on_changed(update)
    sl_sag.on_changed(update)
    plt.show()


# ---------------------------------------------------------------------------
# PNG slice browser
# ---------------------------------------------------------------------------

def load_png_metadata(processed_dir: Path) -> list[dict]:
    meta_csv = processed_dir / "metadata.csv"
    if not meta_csv.exists():
        return []
    with open(meta_csv, newline="") as f:
        return list(csv.DictReader(f))


def browse_png_slices(
    processed_dir: Path,
    subject: str | None = None,
    modality: str | None = None,
    participants: dict | None = None,
) -> None:
    """Interactive prev/next browser for processed 2D PNG slices."""
    rows = load_png_metadata(processed_dir)
    norm_sub = normalize_subject(subject)

    if rows:
        if norm_sub:
            rows = [r for r in rows if r.get("subject") == norm_sub]
        if modality:
            rows = [r for r in rows if r.get("modality", "").upper() == modality.upper()]
        pngs = [Path(r["png_path"]) for r in rows]
    else:
        pngs = sorted(processed_dir.rglob("*.png"))

    pngs = [p for p in pngs if p.exists()]
    if not pngs:
        raise FileNotFoundError("No PNG slices found for the given filters.")

    print(f"Found {len(pngs)} PNG slices.")
    meta_for = {Path(r["png_path"]): r for r in rows} if rows else {}
    state = {"idx": 0}

    fig, (img_ax, info_ax) = plt.subplots(
        1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [3, 1]}
    )
    plt.subplots_adjust(bottom=0.18)
    info_ax.axis("off")

    def render(idx: int) -> None:
        p = pngs[idx]
        img_ax.clear()
        img_ax.imshow(plt.imread(str(p)), cmap="gray")
        img_ax.axis("off")

        row = meta_for.get(p, {})
        sub = row.get("subject", "")
        fig.suptitle(f"[{idx+1}/{len(pngs)}]  {p.name}  {sub}", fontsize=10)

        lines = []
        if row:
            lines += [
                f"Subject : {row.get('subject', 'n/a')}",
                f"Session : {row.get('session', 'n/a')}",
                f"Modality: {row.get('modality', 'n/a')}",
                f"Slice   : {row.get('slice_index', 'n/a')}",
                f"Split   : {row.get('split', 'n/a')}",
            ]
            if participants and sub in participants:
                lines += ["", format_metadata(participants[sub])]

        info_ax.clear()
        info_ax.axis("off")
        info_ax.set_title("Participant Info", fontsize=9)
        if lines:
            info_ax.text(0.05, 0.95, "\n".join(lines), transform=info_ax.transAxes,
                         fontsize=8, va="top", family="monospace",
                         bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.4))
        fig.canvas.draw_idle()

    render(0)

    sl_ax = fig.add_axes([0.12, 0.08, 0.55, 0.03])
    slider = Slider(sl_ax, "Slice", 0, len(pngs) - 1, valinit=0, valstep=1)

    def on_slider(val: float) -> None:
        state["idx"] = int(val)
        render(state["idx"])

    slider.on_changed(on_slider)

    btn_prev = Button(fig.add_axes([0.70, 0.08, 0.07, 0.03]), "◀ Prev")
    btn_next = Button(fig.add_axes([0.79, 0.08, 0.07, 0.03]), "Next ▶")

    def on_prev(_) -> None:
        slider.set_val(max(0, state["idx"] - 1))

    def on_next(_) -> None:
        slider.set_val(min(len(pngs) - 1, state["idx"] + 1))

    btn_prev.on_clicked(on_prev)
    btn_next.on_clicked(on_next)
    plt.show()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    target = args.bids_root.expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"Path does not exist: {target}")

    # If a direct NIfTI file is given, bypass discovery entirely.
    if target.is_file() and target.suffix in (".gz", ".nii"):
        image = nib.as_closest_canonical(nib.load(str(target)))
        volume = extract_volume(image)
        zooms = image.header.get_zooms()[:3]
        print(f"File          : {target}")
        print(f"Shape         : {volume.shape}")
        print(f"Voxel spacing : {zooms[0]:.3f} x {zooms[1]:.3f} x {zooms[2]:.3f} mm")
        visualize_volume(volume=volume, title=target.name, cmap=args.cmap)
        return

    bids_root = target
    tsv_path = find_participants_tsv(bids_root, args.participants)
    participants: dict = {}
    if tsv_path:
        participants = load_participants(tsv_path)
        print(f"Loaded {len(participants)} participant records from {tsv_path.name}")

    # PNG browser mode
    if args.mode == "png":
        if not args.processed_dir:
            raise ValueError("--processed-dir is required for --mode png")
        browse_png_slices(
            processed_dir=args.processed_dir.expanduser().resolve(),
            subject=args.subject,
            modality=args.modality,
            participants=participants or None,
        )
        return

    # NIfTI viewer mode
    matches = discover_bids_files(bids_root, modality=args.modality, subject=args.subject)

    if args.list:
        print_matches(matches) if matches else print("No NIfTI files found.")
        return

    selected = choose_scan(matches, args.index)
    image = nib.as_closest_canonical(nib.load(str(selected)))
    volume = extract_volume(image)

    zooms = image.header.get_zooms()[:3]
    print(f"File          : {selected}")
    print(f"Shape         : {volume.shape}")
    print(f"Voxel spacing : {zooms[0]:.3f} x {zooms[1]:.3f} x {zooms[2]:.3f} mm")

    sub = subject_from_path(selected)
    metadata_text = ""
    if sub and sub in participants:
        metadata_text = format_metadata(participants[sub])
        print(f"Participant   : {sub}")

    mask_volume: np.ndarray | None = None
    if args.mask_dir and sub:
        mask_dir = args.mask_dir.expanduser().resolve()
        mask_path = find_mask(sub, mask_dir)
        if mask_path:
            print(f"Mask          : {mask_path}")
            mask_img = nib.as_closest_canonical(nib.load(str(mask_path)))
            mask_raw = extract_volume(mask_img)
            if mask_raw.shape == volume.shape:
                mask_volume = mask_raw
            else:
                print(f"Warning: mask shape {mask_raw.shape} != volume shape {volume.shape} — overlay skipped.")
        else:
            print(f"No mask found for {sub} in {mask_dir}")

    visualize_volume(
        volume=volume,
        title=selected.name,
        cmap=args.cmap,
        mask=mask_volume,
        metadata_text=metadata_text,
    )


if __name__ == "__main__":
    main()
