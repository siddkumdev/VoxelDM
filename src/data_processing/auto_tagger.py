import os
import glob
import json
import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg') # MUST be called before importing pyplot
import matplotlib.pyplot as plt
import csv
import io
import base64
from openai import OpenAI
import gc
import re # Added for XML extraction

# --- Configuration ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "Data", "processed_builds", "processed_builds_2")
DICT_PATH = os.path.join(PROJECT_ROOT, "Data", "tok2block.json")
OUTPUT_CSV = os.path.join(PROJECT_ROOT, "minecraft_build_labels_2.csv")

print(f"Checking for Dictionary at: {DICT_PATH}")
print(f"Checking for H5 Data at: {DATA_DIR}")

# Point the OpenAI client to your local LM Studio server
client = OpenAI(base_url="http://localhost:1234/v1", api_key="lm-studio")

# Load vocabulary
with open(DICT_PATH, 'r') as f:
    tok2block = json.load(f)
block2tok = {v: int(k) for k, v in tok2block.items()}
air_id = block2tok.get("minecraft:air", 0)

def extract_top_materials(voxel_array):
    unique, counts = np.unique(voxel_array, return_counts=True)
    material_counts = {}
    for block_id, count in zip(unique, counts):
        if block_id != air_id and str(block_id) in tok2block:
            clean_name = tok2block[str(block_id)].replace('minecraft:', '').split('[')[0].replace('_', ' ')
            if clean_name in material_counts:
                material_counts[clean_name] += count
            else:
                material_counts[clean_name] = count
    return ", ".join(sorted(material_counts, key=material_counts.get, reverse=True)[:4])

def render_build_to_image(h5_path):
    with h5py.File(h5_path, 'r') as hf:
        key = list(hf.keys())[0]
        voxel_array = np.array(hf[key])
        
    x, y, z = np.where(voxel_array != air_id)
    
    if len(x) == 0:
        return None, None

    # --- SPEEDUP: Voxel Subsampling ---
    if len(x) > 2000:
        step = len(x) // 2000
        x, y, z = x[::step], y[::step], z[::step]
        
    materials_string = extract_top_materials(voxel_array)
        
    # --- SPEEDUP: Smaller Figure & DPI ---
    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(x, y, z, c='gray', marker='s', s=2, alpha=0.7)
    
    ptp_x, ptp_y, ptp_z = np.ptp(x), np.ptp(y), np.ptp(z)
    ax.set_box_aspect((ptp_x if ptp_x > 0 else 1.0, 
                       ptp_y if ptp_y > 0 else 1.0, 
                       ptp_z if ptp_z > 0 else 1.0))
    
    ax.axis('off') 
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=80, bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    fig.clf() 
    gc.collect() 
    buf.seek(0)
    return buf.read(), materials_string
def generate_text_label(image_bytes, materials):
    base64_image = base64.b64encode(image_bytes).decode('utf-8')
    
    try:
        # --- TRUE FEW-SHOT CHAT HISTORY ---
        response = client.chat.completions.create(
            model="local-model", 
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert Minecraft architectural tagger. Your ONLY function is to output a single line of exactly 12 comma-separated tags. "
                        "You MUST NOT explain your reasoning, write introductions, or use sentences. "
                        "Your tags MUST follow this exact order and cover these 12 categories: "
                        "[1. Materials], [2. Shape], [3. Roof], [4. Foundation], [5. Vibe], [6. Complexity], "
                        "[7. Symmetry], [8. Verticality], [9. Openness], [10. Color Palette], [11. Era/Style], [12. Structural Form]."
                    )
                },
                {
                    "role": "user",
                    "content": "Materials: spruce wood, cobblestone\n(Assume an image of a house is attached)"
                },
                {
                    "role": "assistant",
                    "content": "spruce wood and cobblestone, blocky, pitched roof, ground-level, cozy, simple, asymmetrical, multi-level, enclosed, earthy tones, medieval, house"
                },
                {
                    "role": "user",
                    "content": "Materials: dirt, bedrock, grass block\n(Assume an image of flat terrain is attached)"
                },
                {
                    "role": "assistant",
                    "content": "dirt and bedrock and grass, flat, no roof, ground-level, peaceful, simple, asymmetrical, squat, open, natural colors, ancient, terrain"
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Materials: {materials}"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}}
                    ]
                }
            ],
            temperature=0.1, 
            max_tokens=500, 
            timeout=15, 
            extra_body={"reasoning": "off","cache_prompt": False }
        )
        
        full_content = response.choices[0].message.content.strip()
        
        # --- THE STREAMLINED CLEANER ---
        clean_tags = full_content.replace('\n', ' ').strip()
        
        # FIXED Aggressive Failsafe: Only block actual AI conversational filler
        forbidden_phrases = ["The user wants", "Applying the rules", "Task:", "MUST include", "I need to", "Here are the tags"]
        
        if any(phrase in clean_tags for phrase in forbidden_phrases) or clean_tags.count(',') < 5:
            clean_tags = f"{materials}, basic geometry, simple structure, outdoor, natural, ground-level"
            
        clean_tags = clean_tags.lstrip('-* >:').replace('Actual Output:', '').strip()

        return clean_tags

    except Exception as e:
        return f"ERROR: {str(e)}"

def process_single_file(file_path):
    """Processes a single file sequentially."""
    filename = os.path.basename(file_path)
    try:
        image_bytes, materials = render_build_to_image(file_path)
        
        if image_bytes is None:
            return filename, None, "Skipped (Empty File)"
            
        description = generate_text_label(image_bytes, materials)
        
        if description and not description.startswith("ERROR"):
            return filename, description, "Success"
        else:
            return filename, None, description 
            
    except Exception as e:
        return filename, None, f"Exception: {e}"

def main():
    if not os.path.exists(DATA_DIR):
        print(f"ERROR: The directory '{DATA_DIR}' does not exist.")
        return

    h5_files = glob.glob(os.path.join(DATA_DIR, "*.h5"))
    if len(h5_files) == 0:
        print("No files found to process. Exiting.")
        return

    # --- Resume Logic ---
    processed_files = set()
    if os.path.isfile(OUTPUT_CSV):
        try:
            with open(OUTPUT_CSV, 'r', newline='', encoding='utf-8') as csvfile:
                reader = csv.reader(csvfile)
                next(reader, None) 
                for row in reader:
                    if row: 
                        processed_files.add(row[0].strip()) 
            print(f"Loaded {len(processed_files)} filenames from existing CSV.")
        except Exception as e:
            print(f"Warning: Could not read existing CSV ({e}). Starting fresh.")

    files_to_process = [f for f in h5_files if os.path.basename(f) not in processed_files]
    
    print(f"Skipping {len(h5_files) - len(files_to_process)} already processed files.")
    print(f"Processing {len(files_to_process)} new files sequentially.\n")

    if not files_to_process:
        print("All files in this folder have already been tagged. Nothing to do!")
        return

    file_exists = os.path.isfile(OUTPUT_CSV)
    
    with open(OUTPUT_CSV, 'a', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        if not file_exists:
            writer.writerow(['filename', 'text_prompt'])
            
        # --- Sequential Processing Engine ---
        completed = 0
        for file_path in files_to_process:
            completed += 1
            filename, tags, status = process_single_file(file_path)
            
            if tags:
                print(f"[{completed}/{len(files_to_process)}] {filename} -> {tags}")
                writer.writerow([filename, tags])
                csvfile.flush() 
            else:
                print(f"[{completed}/{len(files_to_process)}] {filename} -> {status}")

    print("\nBatch processing complete!")

if __name__ == "__main__":
    main()