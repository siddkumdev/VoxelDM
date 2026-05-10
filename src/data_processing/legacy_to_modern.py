import os
import glob
import json
import h5py
import numpy as np
import amulet

# --- Configuration ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

INPUT_DIR = os.path.join(PROJECT_ROOT, "Downloaded_Schematics_pmc") 
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "Data", "processed_builds", "processed_builds_pmc")
DICT_PATH = os.path.join(PROJECT_ROOT, "Data", "tok2block.json")

print(f"Loading Block Dictionary from: {DICT_PATH}")

with open(DICT_PATH, 'r') as f:
    tok2block = json.load(f)

block2tok = {v: int(k) for k, v in tok2block.items()}
air_id = block2tok.get("minecraft:air", 0)

def convert_legacy_to_h5_via_amulet(filepath, h5_path):
    level = None
    try:
        level = amulet.load_level(filepath)
        dimension = level.dimensions[0]
        
        # --- THE TRANSLATION FIX ---
        # 1. Boot up Amulet's Java 1.20 translator
        translator = level.translation_manager.get_version("java", (1, 20, 0)).block
        
        # 2. Build a lightning-fast mapping dictionary using STRING keys
        universal_to_modern_map = {}
        for block in level.block_palette:
            try:
                # Translate Amulet's universal block to a modern Java block
                java_block, _, _ = translator.from_universal(block)
                # Extract the pure modern string (e.g. "minecraft:oak_planks")
                modern_name = f"{java_block.namespace}:{java_block.base_name}"
                universal_to_modern_map[str(block)] = modern_name # <--- FIXED KEY
            except Exception:
                # Fallback to air if a weird modded block fails translation
                universal_to_modern_map[str(block)] = "minecraft:air" # <--- FIXED KEY
        # ---------------------------

        selection_group = level.bounds(dimension)
        if not selection_group.selection_boxes:
            return False, "Schematic has no bounding box data."
            
        box = selection_group.selection_boxes[0]
        min_x, min_y, min_z = box.min
        max_x, max_y, max_z = box.max
        
        width = max_x - min_x
        height = max_y - min_y
        length = max_z - min_z
        
        voxel_array = np.full((width, height, length), air_id, dtype=np.int32)
        
        # 3. Iterate through the grid
        for x in range(min_x, max_x):
            for y in range(min_y, max_y):
                for z in range(min_z, max_z):
                    try:
                        # Grab the universal block object
                        universal_block = level.get_block(x, y, z, dimension)
                        
                        # Use the string representation to guarantee a dictionary match
                        modern_name = universal_to_modern_map.get(str(universal_block), "minecraft:air") # <--- FIXED LOOKUP
                        
                        if modern_name == "minecraft:air":
                            continue
                            
                        if modern_name in block2tok:
                            arr_x = x - min_x
                            arr_y = y - min_y
                            arr_z = z - min_z
                            voxel_array[arr_x, arr_y, arr_z] = block2tok[modern_name]
                        else:
                            return False, f"Missing token for translated block: {modern_name}"
                            
                    except Exception:
                        pass # Skips void areas
        
        with h5py.File(h5_path, 'w') as hf:
            hf.create_dataset('tensor', data=voxel_array, compression='gzip')
            
        return True, "Converted successfully via Modern Java Translation"
        
    except Exception as e:
        error_str = str(e)
        if "Sponge Schematic Version" in error_str:
            return False, "Sponge format detected. Amulet does not support this."
        return False, f"Amulet Parsing Error: {error_str}"
        
    finally:
        # Ensures Amulet properly shuts down without screaming about its missing history_db
        if level is not None:
            import sys
            import os
            
            # Mute the console's error output temporarily
            old_stderr = sys.stderr
            sys.stderr = open(os.devnull, 'w')
            
            try:
                level.close()
                del level # Force Python to delete it right now while the console is muted
            except:
                pass
            finally:
                # Unmute the console so our script can keep printing
                sys.stderr.close()
                sys.stderr = old_stderr

def main():
    if not os.path.exists(INPUT_DIR):
        print(f"Directory not found: {INPUT_DIR}")
        return
        
    os.makedirs(OUTPUT_DIR, exist_ok=True)
        
    target_files = glob.glob(os.path.join(INPUT_DIR, "*.schematic"))
    
    if not target_files:
        print("No .schematic files found to convert.")
        return
        
    print(f"Translating and Voxelizing {len(target_files)} Legacy Schematics...\n")
    
    success_count = 0
    for i, filepath in enumerate(target_files):
        filename = os.path.basename(filepath)
        
        base_name = os.path.splitext(filename)[0]
        h5_filename = f"{base_name}.h5"
        h5_path = os.path.join(OUTPUT_DIR, h5_filename)
        
        print(f"[{i+1}/{len(target_files)}] Translating {filename}...")
        
        success, info = convert_legacy_to_h5_via_amulet(filepath, h5_path)
        
        if success:
            print(f"  -> SUCCESS: {info}")
            success_count += 1
        else:
            print(f"  -> FAILED: {info}")

    print(f"\n✅ Finished! Successfully salvaged and converted {success_count} legacy files to .h5 format.")

if __name__ == "__main__":
    main()