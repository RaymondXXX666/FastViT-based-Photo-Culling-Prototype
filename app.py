import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import imagehash


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def load_image_cv(path: str):
    """Load image as OpenCV BGR image."""
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Failed to load image: {path}")
    return img


def sharpness_score(img_bgr) -> float:
    """
    Estimate image sharpness using variance of Laplacian.
    Higher value usually means sharper image.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def exposure_score(img_bgr):
    """
    Estimate exposure from grayscale brightness.
    Return mean brightness and label.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mean_brightness = float(np.mean(gray))

    if mean_brightness < 70:
        label = "Underexposed"
    elif mean_brightness > 190:
        label = "Overexposed"
    else:
        label = "Good"

    return mean_brightness, label


def perceptual_hash(path: str):
    """
    Generate perceptual hash for similarity grouping.
    Similar images usually have small hash distance.
    """
    img = Image.open(path).convert("RGB")
    return imagehash.phash(img)


def group_similar_images(image_paths, threshold=8):
    """
    Group images by perceptual hash distance.
    Smaller threshold = stricter similarity.
    """
    hashes = {path: perceptual_hash(path) for path in image_paths}
    groups = {}
    group_id = 1

    assigned = set()

    for path in image_paths:
        if path in assigned:
            continue

        current_group = [path]
        assigned.add(path)

        for other_path in image_paths:
            if other_path in assigned:
                continue

            distance = hashes[path] - hashes[other_path]
            if distance <= threshold:
                current_group.append(other_path)
                assigned.add(other_path)

        groups[group_id] = current_group
        group_id += 1

    return groups


def recommend_image(sharpness, exposure_label, is_best_in_group):
    """
    Simple rule-based recommendation.
    This is intentionally explainable.
    """
    reasons = []

    if sharpness < 80:
        reasons.append("Blurry")
    elif sharpness < 150:
        reasons.append("Slightly soft")
    else:
        reasons.append("Sharp")

    if exposure_label != "Good":
        reasons.append(exposure_label)
    else:
        reasons.append("Good exposure")

    if not is_best_in_group:
        reasons.append("Similar to a better shot")

    if sharpness < 80:
        recommendation = "Reject"
    elif not is_best_in_group and sharpness < 150:
        recommendation = "Reject"
    elif exposure_label != "Good":
        recommendation = "Review"
    elif not is_best_in_group:
        recommendation = "Review"
    else:
        recommendation = "Keep"

    return recommendation, ", ".join(reasons)


def analyze_folder(folder_path: str):
    folder = Path(folder_path)

    image_paths = [
        str(p)
        for p in folder.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    image_paths = sorted(image_paths)

    if not image_paths:
        return pd.DataFrame()

    similar_groups = group_similar_images(image_paths)

    path_to_group = {}
    for gid, paths in similar_groups.items():
        for path in paths:
            path_to_group[path] = gid

    raw_results = []

    for path in image_paths:
        img_bgr = load_image_cv(path)

        sharpness = sharpness_score(img_bgr)
        brightness, exposure_label = exposure_score(img_bgr)

        raw_results.append({
            "path": path,
            "filename": os.path.basename(path),
            "sharpness": sharpness,
            "brightness": brightness,
            "exposure": exposure_label,
            "group": path_to_group[path],
        })

    df = pd.DataFrame(raw_results)

    # Find best sharpness image in each group
    best_paths = set()
    for group_id, group_df in df.groupby("group"):
        best_row = group_df.sort_values("sharpness", ascending=False).iloc[0]
        best_paths.add(best_row["path"])

    recommendations = []
    reasons = []

    for _, row in df.iterrows():
        is_best = row["path"] in best_paths
        rec, reason = recommend_image(
            row["sharpness"],
            row["exposure"],
            is_best
        )
        recommendations.append(rec)
        reasons.append(reason)

    df["recommendation"] = recommendations
    df["reason"] = reasons

    return df


def main():
    st.set_page_config(
        page_title="Photo Culling Assistant",
        layout="wide"
    )

    st.title("Photo Culling Assistant Demo")
    st.caption(
        "A lightweight explainable workflow for helping photographers review large image sets faster."
    )

    folder_path = st.text_input(
        "Image folder path",
        value="sample_photos"
    )

    threshold = st.slider(
        "Similarity threshold",
        min_value=2,
        max_value=20,
        value=8,
        help="Higher value groups more images together."
    )

    if st.button("Analyze photos"):
        if not os.path.exists(folder_path):
            st.error("Folder does not exist.")
            return

        with st.spinner("Analyzing images..."):
            df = analyze_folder(folder_path)

        if df.empty:
            st.warning("No images found.")
            return

        st.subheader("Summary")

        col1, col2, col3 = st.columns(3)
        col1.metric("Total photos", len(df))
        col2.metric("Keep", int((df["recommendation"] == "Keep").sum()))
        col3.metric("Review / Reject", int((df["recommendation"] != "Keep").sum()))

        st.subheader("Results")

        for _, row in df.iterrows():
            cols = st.columns([1.2, 2, 1, 1, 1, 1.2, 3])

            with cols[0]:
                st.image(row["path"], width=120)

            cols[1].write(row["filename"])
            cols[2].write(f'{row["sharpness"]:.1f}')
            cols[3].write(f'{row["brightness"]:.1f}')
            cols[4].write(f'Group {row["group"]}')

            if row["recommendation"] == "Keep":
                cols[5].success("Keep")
            elif row["recommendation"] == "Review":
                cols[5].warning("Review")
            else:
                cols[5].error("Reject")

            cols[6].write(row["reason"])

        st.subheader("Raw table")
        st.dataframe(
            df[[
                "filename",
                "sharpness",
                "brightness",
                "exposure",
                "group",
                "recommendation",
                "reason"
            ]],
            use_container_width=True
        )


if __name__ == "__main__":
    main()