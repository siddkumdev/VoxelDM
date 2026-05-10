import os
import glob
import json
import h5py
import numpy as np
import csv
import re
from openai import OpenAI

# --- Configuration ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

# Where your .h5 files live
DATA_DIR = os.path.join(PROJECT_ROOT, "Data", "processed_builds", "processed_builds_pmc")
DICT_PATH = os.path.join(PROJECT_ROOT, "Data", "tok2block.json")
OUTPUT_CSV = os.path.join(PROJECT_ROOT, "minecraft_filename_labels_pmc.csv")

# --- NEW: Where your .json metadata files live ---
JSON_DIR = os.path.join(PROJECT_ROOT, "Downloaded_Schematics_pmc") 

print(f"Checking for Dictionary at: {DICT_PATH}")
print(f"Checking for H5 Data at: {DATA_DIR}")
print(f"Checking for JSON Metadata at: {JSON_DIR}")

# Point the OpenAI client to your local LM Studio server
client = OpenAI(base_url="http://localhost:1234/v1", api_key="lm-studio")

# Load vocabulary
with open(DICT_PATH, 'r') as f:
    tok2block = json.load(f)
block2tok = {v: int(k) for k, v in tok2block.items()}
air_id = block2tok.get("minecraft:air", 0)

def extract_top_materials(h5_path):
    """Opens the file, gets the top blocks, and instantly closes it."""
    try:
        with h5py.File(h5_path, 'r') as hf:
            key = list(hf.keys())[0]
            voxel_array = np.array(hf[key])
            
        unique, counts = np.unique(voxel_array, return_counts=True)
        material_counts = {}
        for block_id, count in zip(unique, counts):
            if block_id != air_id and str(block_id) in tok2block:
                clean_name = tok2block[str(block_id)].replace('minecraft:', '').split('[')[0].replace('_', ' ')
                if clean_name in material_counts:
                    material_counts[clean_name] += count
                else:
                    material_counts[clean_name] = count
                    
        if not material_counts:
            return "unknown"
            
        return ", ".join(sorted(material_counts, key=material_counts.get, reverse=True)[:4])
    except Exception:
        return "unknown"


def get_metadata_for_h5(h5_filename):
    """
    The 'Smart Reader' Method:
    Strips trailing _numbers (e.g., Build_102.h5 -> Build) and looks for Build.json
    """
    name_without_ext = os.path.splitext(h5_filename)[0]
    
    # Regex: Remove an underscore followed by numbers at the very end of the string
    parent_project_name = re.sub(r'_\d+$', '', name_without_ext)
    
    json_path = os.path.join(JSON_DIR, f"{parent_project_name}.json")
    
    metadata = {
        "description": "No description provided.",
        "pmc_tags": "None"
    }
    
    if os.path.exists(json_path):
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
                # Grab description and safely truncate it so we don't blow up the LLM context window
                raw_desc = data.get("description", "").strip()
                if raw_desc:
                    metadata["description"] = raw_desc[:1000] + ("..." if len(raw_desc) > 1000 else "")
                
                # Format the tags into a clean string
                tags_list = data.get("pmc_tags", [])
                if tags_list:
                    metadata["pmc_tags"] = ", ".join(tags_list)
                    
        except Exception as e:
            print(f"    -> Warning: Could not read JSON for {parent_project_name}: {e}")
            
    return metadata

def generate_text_label(clean_filename, materials, metadata):
    try:
        system_instruction = (
            "You are a strict data-categorization AI for a Machine Learning pipeline. "
            "Your ONLY job is to output exactly 10 to 15 descriptive architectural tags. "
            "Do not output any markdown, conversational text, or explanations."
        )

        user_data = (
            "Extract architectural tags based on this Minecraft build data:\n"
            f"Name: '{clean_filename}'\n"
            f"Physical Materials: {materials}\n"
            f"Creator Tags: {metadata['pmc_tags']}\n"
            f"Creator Description: {metadata['description']}\n"
        )

        response = client.chat.completions.create(
            model="local-model", 
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_data}
            ],
            temperature=0.1, 
            max_tokens=500, 
            timeout=15,
            # --- THE FIX: Strict JSON Schema ---
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "minecraft_tags",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "tags": {
                                "type": "array",
                                "items": {
                                    "type": "string"
                                }
                            }
                        },
                        "required": ["tags"]
                    }
                }
            }
        )
        
        full_content = response.choices[0].message.content.strip()
        
        try:
            parsed_data = json.loads(full_content)
            tags_list = parsed_data.get("tags", [])
            
            clean_tags = ", ".join(tags_list).lower()
            return clean_tags
            
        except json.JSONDecodeError:
            return f"ERROR: AI failed to produce valid JSON. Raw output: {full_content}"

    except Exception as e:
        return f"ERROR: {str(e)}"
def process_single_file(file_path):
    filename = os.path.basename(file_path)
    clean_filename = filename.replace(".h5", "").replace("_", " ") 
    
    try:
        materials = extract_top_materials(file_path)
        
        if materials == "unknown":
            return filename, None, "Skipped (Empty File)"
            
        # Call the Smart Reader to grab the sidecar JSON data
        metadata = get_metadata_for_h5(filename)
            
        tags = generate_text_label(clean_filename, materials, metadata)
        
        if tags and not tags.startswith("ERROR"):
            return filename, tags, "Success"
        else:
            return filename, None, tags 
            
    except Exception as e:
        return filename, None, f"Exception: {e}"


def main():
    if not os.path.exists(DATA_DIR):
        print(f"ERROR: The directory '{DATA_DIR}' does not exist.")
        return

    h5_files = glob.glob(os.path.join(DATA_DIR, "*.h5"))
    if len(h5_files) == 0:
        print("No files found.")
        return

    processed_files = set()
    if os.path.isfile(OUTPUT_CSV):
        try:
            with open(OUTPUT_CSV, 'r', newline='', encoding='utf-8') as csvfile:
                reader = csv.reader(csvfile)
                next(reader, None) 
                for row in reader:
                    if row: 
                        processed_files.add(row[0].strip()) 
        except Exception:
            pass

    files_to_process = [f for f in h5_files if os.path.basename(f) not in processed_files]
    
    print(f"Processing {len(files_to_process)} files using the Smart Reader Method...\n")

    with open(OUTPUT_CSV, 'a', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        if not os.path.isfile(OUTPUT_CSV) or os.path.getsize(OUTPUT_CSV) == 0:
            writer.writerow(['filename', 'text_prompt'])
            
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

    print("\nText-based batch tagging complete!")

if __name__ == "__main__":
    main()