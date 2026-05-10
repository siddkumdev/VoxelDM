import json
import os

OLD_JSON = "Data/tok2block.json"
NEW_JSON = "Data/smart_tok2block.json"
TRANSLATION_MAP = "Data/translation_map.json"

def main():
    print("Loading original massive palette...")
    with open(OLD_JSON, 'r') as f:
        old_palette = json.load(f)

    new_palette = {}
    old_to_new_mapping = {}
    base_block_list = []

    for old_id_str, full_name in old_palette.items():
        old_id = int(old_id_str)
        
        # --- THE MAGIC SLICE ---
        # Splits "minecraft:oak_stairs[facing=north]" into just "minecraft:oak_stairs"
        base_name = full_name.split('[')[0]
        
        # OPTIONAL: If you want to keep Log orientations to prevent them all facing up, uncomment this:
        # if "log" in base_name and "axis" in full_name:
        #     # Extracts axis=x/y/z and appends it back
        #     axis_val = [p for p in full_name.split('[')[1].strip(']').split(',') if 'axis' in p][0]
        #     base_name = f"{base_name}[{axis_val}]"

        # Add to our new unique list if we haven't seen it yet
        if base_name not in base_block_list:
            base_block_list.append(base_name)

        # Map the old 4000+ ID to the new 300+ ID
        new_id = base_block_list.index(base_name)
        old_to_new_mapping[str(old_id)] = new_id

    # Create the clean, numbered dictionary
    for new_id, base_name in enumerate(base_block_list):
        new_palette[str(new_id)] = base_name

    # Save the new files
    with open(NEW_JSON, 'w') as f:
        json.dump(new_palette, f, indent=4)

    with open(TRANSLATION_MAP, 'w') as f:
        json.dump(old_to_new_mapping, f, indent=4)

    print(f"\n🎉 Palette successfully compressed!")
    print(f"   -> Old Size: {len(old_palette)} blocks")
    print(f"   -> New Size: {len(new_palette)} blocks")
    
    # CRITICAL: Find the new ID for Air
    air_id = base_block_list.index("minecraft:air")
    print(f"\n⚠️ IMPORTANT: 'minecraft:air' is now ID {air_id}.")
    print("   You MUST update the 'air_id' variable in your dataset.py and train scripts to this new number!")

if __name__ == "__main__":
    main()