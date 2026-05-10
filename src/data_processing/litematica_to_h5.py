import os
import glob
import json
import h5py
import numpy as np
from litemapy import Schematic
from nbt import nbt

# --- Configuration ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../.."))

INPUT_DIR = os.path.join(PROJECT_ROOT, "filtered_48x48") 
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "Data", "processed_builds", "processed_builds_48x48")
DICT_PATH = os.path.join(PROJECT_ROOT, "Data", "tok2block.json")

print(f"Checking for Schematics in: {INPUT_DIR}")
print(f"Checking for Dictionary at: {DICT_PATH}")

# 1. Load the Vocabulary
with open(DICT_PATH, 'r') as f:
    tok2block = json.load(f)

block2tok = {v: int(k) for k, v in tok2block.items()}
air_id = block2tok.get("minecraft:air", 0)

# --- HELPER: Fast VarInt Decoder for .schem files ---
def decode_varints(byte_array):
    """Decodes a Minecraft VarInt byte array into a list of integers."""
    varints = []
    i = 0
    length = len(byte_array)
    while i < length:
        val = 0
        shift = 0
        while True:
            b = byte_array[i]
            i += 1
            val |= (b & 0x7F) << shift
            shift += 7
            if (b & 0x80) == 0:
                break
        varints.append(val)
    return varints

# --- EXTRACTOR 1: Litematica ---
def convert_litematica_to_h5(litematic_path, h5_path):
    try:
        schem = Schematic.load(litematic_path)
        region = list(schem.regions.values())[0]
        
        abs_width = abs(region.width)
        abs_height = abs(region.height)
        abs_length = abs(region.length)
        
        voxel_array = np.full((abs_width, abs_height, abs_length), air_id, dtype=np.int32)
        
        for i, x in enumerate(region.xrange()):
            for j, y in enumerate(region.yrange()):
                for k, z in enumerate(region.zrange()):
                    
                    block = region.getblock(x, y, z)
                    block_name = block.id 
                    
                    if block_name == "minecraft:air": continue 
                        
                    base_block_name = block_name.split('[')[0]
                    
                    if base_block_name in block2tok:
                        voxel_array[i, j, k] = block2tok[base_block_name]
                    else:
                        return False, f"Contains unknown/modded block: {base_block_name}"
                        
        with h5py.File(h5_path, 'w') as hf:
            hf.create_dataset('tensor', data=voxel_array, compression='gzip')
            
        return True, "Converted successfully"
        
    except Exception as e:
        error_msg = str(e)
        if "Not a gzipped file" in error_msg:
            return False, "FILE IS ZIPPED. Rename to .zip and extract it."
        return False, f"Corrupted Litematica: {error_msg}"

# --- EXTRACTOR 2: Sponge Schematic (.schem) ---
def convert_schem_to_h5(schem_path, h5_path):
    try:
        nbt_file = nbt.NBTFile(schem_path, 'rb')
        
        # Ensure it's the modern Sponge format, not the ancient MCEdit format
        if 'Palette' not in nbt_file or 'BlockData' not in nbt_file:
            return False, "Old MCEdit format detected. Only modern Sponge .schem is supported."

        width = nbt_file.get('Width', nbt_file.get('width')).value
        height = nbt_file.get('Height', nbt_file.get('height')).value
        length = nbt_file.get('Length', nbt_file.get('length')).value

        # Reverse the palette dictionary (ID -> Block Name)
        id_to_name = {tag.value: name for name, tag in nbt_file['Palette'].items()}

        # Unpack the compressed 3D grid
        block_ids = decode_varints(nbt_file['BlockData'].value)
        
        voxel_array = np.full((width, height, length), air_id, dtype=np.int32)

        for index, b_id in enumerate(block_ids):
            # Sponge stores coordinates sequentially: (y * length + z) * width + x
            y = index // (width * length)
            z = (index % (width * length)) // width
            x = index % width

            full_name = id_to_name.get(b_id, "minecraft:air")
            base_name = full_name.split('[')[0]

            if base_name == "minecraft:air": continue
            
            # Ensure format parity: Sponge sometimes drops the 'minecraft:' prefix
            if ":" not in base_name: 
                base_name = f"minecraft:{base_name}"

            if base_name in block2tok:
                voxel_array[x, y, z] = block2tok[base_name]
            else:
                return False, f"Contains unknown block: {base_name}"

        with h5py.File(h5_path, 'w') as hf:
            hf.create_dataset('tensor', data=voxel_array, compression='gzip')
            
        return True, "Converted successfully"
        
    except Exception as e:
        return False, f"Corrupted .schem file: {str(e)}"

def main():
    if not os.path.exists(INPUT_DIR):
        print(f"Creating input directory at {INPUT_DIR}. Please place your files there.")
        os.makedirs(INPUT_DIR)
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Grab both formats
    litematic_files = glob.glob(os.path.join(INPUT_DIR, "*.litematic"))
    schem_files = glob.glob(os.path.join(INPUT_DIR, "*.schem"))
    all_files = litematic_files + schem_files
    
    if not all_files:
        print("No .litematic or .schem files found in the raw folder!")
        return
        
    print(f"Found {len(all_files)} schematics to convert.\n")
    
    for i, file_path in enumerate(all_files):
        filename = os.path.basename(file_path)
        
        # Replace either extension with .h5
        h5_filename = filename.replace(".litematic", ".h5").replace(".schem", ".h5")
        h5_path = os.path.join(OUTPUT_DIR, h5_filename)
        
        if os.path.exists(h5_path):
            print(f"[{i+1}/{len(all_files)}] Skipping {filename} (Already exists)")
            continue
            
        print(f"[{i+1}/{len(all_files)}] Converting {filename}...")
        
        # Route to the correct extractor based on the file extension
        if filename.endswith(".litematic"):
            success, info = convert_litematica_to_h5(file_path, h5_path)
        elif filename.endswith(".schem"):
            success, info = convert_schem_to_h5(file_path, h5_path)
        
        if success:
            print("  -> Success!")
        else:
            print(f"  -> FAILED: {info}")

if __name__ == "__main__":
    main()