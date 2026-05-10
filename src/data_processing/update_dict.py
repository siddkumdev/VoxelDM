import json
import os
import urllib.request

# --- Configuration ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DICT_PATH = os.path.join(PROJECT_ROOT, "Data", "tok2block.json")

def update_dictionary():
    print(f"Loading existing dictionary from {DICT_PATH}...")
    with open(DICT_PATH, 'r') as f:
        tok2block = json.load(f)

    # Find the highest existing ID so we don't overwrite anything
    existing_ids = [int(k) for k in tok2block.keys() if k.isdigit()]
    highest_id = max(existing_ids) if existing_ids else 0
    
    # Create a set of existing block names to check against quickly
    existing_blocks = set(tok2block.values())
    
    print(f"Current dictionary has {len(existing_blocks)} blocks. Highest ID is {highest_id}.")
    print("Fetching 1.21.11 block data from PrismarineJS...")

    # Fetch the modern block list
    url = "https://raw.githubusercontent.com/PrismarineJS/minecraft-data/master/data/pc/1.21.11/blocks.json"
    
    try:
        req = urllib.request.urlopen(url)
        mc_data = json.loads(req.read())
    except Exception as e:
        print(f"Failed to fetch data: {e}")
        return

    added_count = 0

    # Iterate through the modern blocks and append missing ones
    for block in mc_data:
        # Prismarine data provides just the name (e.g., "cherry_log"), so we add the namespace
        block_name = f"minecraft:{block['name']}"
        
        if block_name not in existing_blocks:
            highest_id += 1
            tok2block[str(highest_id)] = block_name
            existing_blocks.add(block_name)
            added_count += 1
            
    print(f"Found and appended {added_count} new 1.21+ blocks!")

    # Save the updated dictionary
    with open(DICT_PATH, 'w') as f:
        json.dump(tok2block, f, indent=4)
        
    print("Dictionary successfully updated!")

if __name__ == "__main__":
    update_dictionary()