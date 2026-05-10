import os
import shutil
from nbt import nbt

import sys
# --- PATH FIX ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "model"))
sys.path.extend([SCRIPT_DIR, MODEL_DIR])

import config

# ── Configuration ──────────────────────────────────────────────────────────────
# The folder where you dumped all your downloaded .schem files
SOURCE_FOLDER = "Data\processed_builds\processed_builds_final" 

# The folder where the safe files will go
DESTINATION_FOLDER = "filtered_48x48" 
# ───────────────────────────────────────────────────────────────────────────────

def check_dimensions(file_path):
    """Reads the NBT header of a .schem file to check its absolute dimensions."""
    try:
        # Load the NBT file (this is incredibly fast)
        nbt_file = nbt.NBTFile(file_path, 'rb')
        
        # .schem files store dimensions in the root tags. 
        # We check both Capitalized and lowercase just in case the file is from an older MCEdit format.
        width = nbt_file.get('Width', nbt_file.get('width')).value
        height = nbt_file.get('Height', nbt_file.get('height')).value
        length = nbt_file.get('Length', nbt_file.get('length')).value

        # Check against our 48x48x48 limit
        is_safe = (width <= config.MAX_WIDTH and height <= config.MAX_HEIGHT and length <= config.MAX_LENGTH)

        return is_safe, (width, height, length)

    except Exception as e:
        # If the file is corrupted, not NBT, or missing dimensions, reject it
        return False, None

def main():
    print(f"🛡️ Starting the .schem Data Bouncer...")
    print(f"Scanning '{SOURCE_FOLDER}' for builds <= {config.MAX_WIDTH}x{config.MAX_HEIGHT}x{config.MAX_LENGTH}\n")

    os.makedirs(DESTINATION_FOLDER, exist_ok=True)

    passed_count = 0
    rejected_count = 0
    error_count = 0

    if not os.path.exists(SOURCE_FOLDER):
        print(f"❌ Error: Could not find the source folder '{SOURCE_FOLDER}'.")
        return

    # Look specifically for .schem and .schematic files
    files = [f for f in os.listdir(SOURCE_FOLDER) if f.endswith('.schem') or f.endswith('.schematic')]
    
    for filename in files:
        source_path = os.path.join(SOURCE_FOLDER, filename)
        
        is_safe, dimensions = check_dimensions(source_path)

        if is_safe:
            dest_path = os.path.join(DESTINATION_FOLDER, filename)
            shutil.copy2(source_path, dest_path)
            passed_count += 1
            print(f"  ✅ [PASSED] {filename} {dimensions}")
        elif dimensions is None:
            error_count += 1
            print(f"  ⚠️ [ERROR ] {filename} (Corrupt or Unreadable NBT)")
        else:
            rejected_count += 1
            print(f"  ❌ [REJECT] {filename} {dimensions} - TOO BIG")

    print("\n📊 Filter Summary:")
    print(f"  -> Total Files Scanned: {len(files)}")
    print(f"  -> Successfully Passed: {passed_count}")
    print(f"  -> Rejected (Too Big):  {rejected_count}")
    print(f"  -> Errors (Corrupted):  {error_count}")

if __name__ == "__main__":
    main()