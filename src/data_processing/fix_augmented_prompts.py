"""
fix_augmented_prompts.py

Reads clean_prompts2.csv (17,697 rows, 4,162 unique prompts due to rotation/material
augmentations sharing the same label) and writes clean_prompts3.csv where every row
has a unique conditioning string.

How it works:
  - Rotation suffixes (_rot0/90/180/270) → appends cardinal orientation to prompt
  - Material-swap suffixes (everything after rotation) → already reflected in the
    base prompt because auto_tagger.py reads actual voxel data; suffix is appended
    verbatim as a tiebreaker for any remaining near-duplicates
  - Base builds (no suffix) → prompt unchanged

No LLM calls. Runs in seconds.
"""

import re
import csv
import os

INPUT_CSV  = os.path.join(os.path.dirname(__file__), "..", "..", "clean_prompts2.csv")
OUTPUT_CSV = os.path.join(os.path.dirname(__file__), "..", "..", "clean_prompts3.csv")

ROT_MAP = {
    "rot0":   "facing north",
    "rot90":  "facing east",
    "rot180": "facing south",
    "rot270": "facing west",
}


def parse_filename_suffix(filename: str) -> tuple[str, str]:
    """
    Returns (orientation_tag, material_tag) parsed from the filename stem.
    Both may be empty strings for base builds.

    Examples:
      "A House_rot90.h5"                  → ("facing east", "")
      "A House_rot0_jungle_deepslate.h5"  → ("facing north", "jungle deepslate")
      "A House_jungle_deepslate.h5"       → ("", "jungle deepslate")
      "A House.h5"                        → ("", "")
    """
    stem = filename.removesuffix(".h5")

    rot_match = re.search(r'_(rot\d+)', stem)
    orientation = ""
    material_suffix = ""

    if rot_match:
        orientation = ROT_MAP.get(rot_match.group(1), "")
        after_rot = stem[rot_match.end():]
        material_suffix = after_rot.lstrip("_").replace("_", " ").strip()
    else:
        # No rotation — check for a bare material suffix.
        # Heuristic: if the last underscore-separated token looks like a material
        # keyword (not a number, not the full filename) treat it as a material tag.
        parts = stem.split("_")
        if len(parts) > 1:
            # Only treat as material suffix if the last segment is all lowercase
            # (augmentation names are lowercase; original build names mix case)
            candidate = "_".join(parts[-2:])  # keep up to 2 trailing tokens
            if candidate == candidate.lower() and len(candidate) > 3:
                material_suffix = candidate.replace("_", " ").strip()

    return orientation, material_suffix


def build_unique_prompt(base_prompt: str, orientation: str, material_tag: str) -> str:
    extras = [p for p in [orientation, material_tag] if p]
    if not extras:
        return base_prompt
    return f"{base_prompt} ({', '.join(extras)})"


def main():
    input_path  = os.path.abspath(INPUT_CSV)
    output_path = os.path.abspath(OUTPUT_CSV)

    if not os.path.exists(input_path):
        print(f"ERROR: {input_path} not found.")
        return

    rows_in  = 0
    rows_out = 0
    unique_before = set()
    unique_after  = set()

    with open(input_path, newline="", encoding="utf-8") as fin, \
         open(output_path, "w", newline="", encoding="utf-8") as fout:

        reader = csv.DictReader(fin)
        writer = csv.DictWriter(fout, fieldnames=["filename", "prompt"])
        writer.writeheader()

        for row in reader:
            filename    = row["filename"].strip()
            base_prompt = row["prompt"].strip() if row["prompt"] else ""

            rows_in += 1
            unique_before.add(base_prompt)

            orientation, material_tag = parse_filename_suffix(filename)
            new_prompt = build_unique_prompt(base_prompt, orientation, material_tag)

            unique_after.add(new_prompt)
            writer.writerow({"filename": filename, "prompt": new_prompt})
            rows_out += 1

    print(f"Done.")
    print(f"  Rows processed : {rows_in}")
    print(f"  Rows written   : {rows_out}")
    print(f"  Unique prompts before : {len(unique_before)}")
    print(f"  Unique prompts after  : {len(unique_after)}")
    print(f"  Output: {output_path}")


if __name__ == "__main__":
    main()
