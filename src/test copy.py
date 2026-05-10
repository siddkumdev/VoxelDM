import os
import glob
import json
import h5py
import numpy as np
import pandas as pd
import re

# --- Configuration ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

INPUT_DIR = os.path.join(PROJECT_ROOT, "Data", "processed_builds", "filtered_h5_48") 
DICT_PATH = os.path.join(PROJECT_ROOT, "Data", "smart_tok2block.json")
OUTPUT_CSV = os.path.join(PROJECT_ROOT, "clean_prompts2.csv")
# -------------------------------------------------------------------------------

def load_reverse_mapping(json_path):
    with open(json_path, 'r') as f:
        tok2block = json.load(f)
    return {int(k): str(v).lower() for k, v in tok2block.items()}

def clean_subject_name(filename):
    """Scrubs internet garbage words from the filename."""
    name = filename.lower().split("_rot")[0].replace(".h5", "")
    name = re.sub(r'\(.*?\)|\[.*?\]', '', name)
    name = re.sub(r'[^a-z\s]', ' ', name)
    
    garbage_words = {"pack", "free", "download", "schematic", "litematic", "updated", "minecraft", "build", "map", "survival"}
    words = [w for w in name.split() if w not in garbage_words and len(w) > 2]
    
    if not words:
        return "structure"
    return " ".join(words)

def get_base_material(block_name):
    """Groups fragmented blocks (stairs, slabs, fences) into broad material families."""
    # Woods
    if "dark_oak" in block_name: return "dark oak wood"
    if "oak" in block_name: return "oak wood"
    if "spruce" in block_name: return "spruce wood"
    if "birch" in block_name: return "birch wood"
    if "jungle" in block_name: return "jungle wood"
    if "acacia" in block_name: return "acacia wood"
    if "cherry" in block_name: return "cherry wood"
    if "mangrove" in block_name: return "mangrove wood"
    if "crimson" in block_name: return "crimson wood"
    if "warped" in block_name: return "warped wood"
    
    # Stones & Minerals
    if "cobbled_deepslate" in block_name: return "cobbled deepslate"
    if "deepslate_brick" in block_name: return "deepslate bricks"
    if "deepslate" in block_name: return "deepslate"
    if "stone_brick" in block_name: return "stone bricks"
    if "cobblestone" in block_name: return "cobblestone"
    if "sandstone" in block_name: return "sandstone"
    if "blackstone" in block_name: return "blackstone"
    if "brick" in block_name: return "bricks"
    if "quartz" in block_name: return "quartz"
    
    # Crafted / Dyes
    if "wool" in block_name: return "wool"
    if "terracotta" in block_name: return "terracotta"
    if "concrete" in block_name: return "concrete"
    if "glass" in block_name: return "glass"
    if "copper" in block_name: return "copper"
    if "iron" in block_name: return "iron"
    
    # Fallback
    return block_name.replace("_", " ")

def generate_caption(file_path, filename, idx_to_block):
    try:
        with h5py.File(file_path, 'r') as hf:
            key = list(hf.keys())[0]
            grid = hf[key][:]
            
        subject = clean_subject_name(filename)
            
        unique_ids, counts = np.unique(grid, return_counts=True)
        
        # Terrain blocks we don't want to mention in the prompt
        ignore_list = ["air", "dirt", "grass_block", "water", "sand", "gravel", "bedrock", "cave_air", "void_air", "structure_void"]
        
        # --- THE FIX: Aggregate by Family ---
        material_counts = {}
        for b_id, count in zip(unique_ids, counts):
            raw_name = idx_to_block.get(b_id, "unknown")
            base_name = raw_name.split('[')[0].replace('minecraft:', '')
            
            # Lowered the strict threshold from 15 to 3 to catch small builds!
            if base_name in ignore_list or count < 3: 
                continue
                
            mat_family = get_base_material(base_name)
            material_counts[mat_family] = material_counts.get(mat_family, 0) + count

        # Sort the grouped families by highest volume
        sorted_mats = sorted(material_counts.items(), key=lambda x: x[1], reverse=True)
        
        # UPGRADED: Grabs up to the top 5 materials
        top_materials = [m[0] for m in sorted_mats[:5]]

        # UPGRADED: Dynamic string formatting for ANY length
        if len(top_materials) > 1:
            mat_string = ", ".join(top_materials[:-1]) + f", and {top_materials[-1]}"
        elif len(top_materials) == 1:
            mat_string = top_materials[0]
        else:
            mat_string = "mixed blocks" # Absolute fallback

        # Measure physical size
        air_id = next((k for k, v in idx_to_block.items() if "air" in v), 18)
        non_air_coords = np.argwhere(grid != air_id)
        
        if len(non_air_coords) == 0:
            return "An empty void."
            
        z_min, y_min, x_min = non_air_coords.min(axis=0)
        z_max, y_max, x_max = non_air_coords.max(axis=0)
        height = y_max - y_min
        width = max(x_max - x_min, z_max - z_min)
        
        size_adj = "standard"
        if height > 35 or width > 35: size_adj = "massive"
        elif height > 25: size_adj = "tall"
        elif width > 25: size_adj = "large"
        elif height < 15 and width < 15: size_adj = "small"

        prompt = f"A {size_adj} {subject} primarily made of {mat_string}."
        return prompt.replace("  ", " ").strip()

    except Exception as e:
        print(f"Error on {filename}: {e}")
        return "A standard structure."

def main():
    print("📝 Starting the Deep-Scan Auto-Caption Engine (V4 - Dynamic Lists)...")
    idx_to_block = load_reverse_mapping(DICT_PATH)
    h5_files = glob.glob(os.path.join(INPUT_DIR, "*.h5"))
    
    data = []
    for i, file_path in enumerate(h5_files):
        filename = os.path.basename(file_path)
        if i % 500 == 0 and i > 0: print(f"  -> Generated {i} prompts...")
        prompt = generate_caption(file_path, filename, idx_to_block)
        data.append({"filename": filename, "prompt": prompt})

    df = pd.DataFrame(data)
    df.to_csv(OUTPUT_CSV, index=False)
    print("\n✅ Deep-Scan Captioning Complete! Look at your clean_prompts2.csv now.")

if __name__ == "__main__":
    main()