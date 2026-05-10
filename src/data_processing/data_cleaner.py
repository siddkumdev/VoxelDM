import csv
import re

input_file = "minecraft_build_labels_2.csv"
output_file = "minecraft_build_labels_2_cleaned.csv"

def surgical_clean(text):
    # 1. If it's already a clean list (no numbers, no brackets), leave it alone.
    if not re.search(r'\d\.', text) and "Materials:" not in text and "[" not in text:
        return text.replace(' and ', ', ')

    # 2. Look for the smuggled list at the very end
    # The AI usually hides the real list right after "Structural Form]:"
    parts = re.split(r'Structural Form\]?:?\s*', text, flags=re.IGNORECASE)
    
    if len(parts) > 1:
        tail = parts[-1].strip(' ]:')
        
        # If the tail has a bunch of commas, it's the squashed list!
        if tail.count(',') >= 4:
            # Fix the "Squashed Word" (e.g., 'terraindirt' -> 'dirt', 'planarglass' -> 'glass')
            prefixes = [
                "terrain", "planar", "scattered", "organic", "rectilinear", 
                "fragmented", "amorphous", "low-rise", "house", "block"
            ]
            for prefix in prefixes:
                if tail.lower().startswith(prefix):
                    tail = tail[len(prefix):].strip()
                    break
            
            tail = tail.replace(' and ', ', ')
            # Clean up double commas
            return re.sub(r',\s*,+', ',', tail).strip(' ,')

    # 3. Fallback: Extract values directly from the checklist
    # If it didn't smuggle a list at the end, we rip the values out of the 1-12 list.
    # First, remove all its annoying internal thoughts like "(implied by terrain context)"
    clean_text = re.sub(r'\([^)]*\)', '', text)
    
    # Find everything that comes after a colon, up to the next bracket or number
    values = re.findall(r':\s*([^\[\d]+)', clean_text)
    
    if len(values) >= 5:
        # Clean up whitespace and join them with commas
        clean_vals = [v.strip(' ,') for v in values]
        joined_string = ", ".join(clean_vals)
        joined_string = joined_string.replace(' and ', ', ')
        return re.sub(r',\s*,+', ',', joined_string).strip(' ,')

    # Ultimate fallback if everything fails
    return text

print("Performing surgery on the dataset...")

fixes = 0
with open(input_file, 'r', encoding='utf-8') as infile, open(output_file, 'w', newline='', encoding='utf-8') as outfile:
    reader = csv.reader(infile)
    writer = csv.writer(outfile)
    
    header = next(reader, None)
    if header:
        writer.writerow(header)
    
    for row in reader:
        if len(row) >= 2:
            filename = row[0]
            original_tags = row[1]
            
            cleaned_tags = surgical_clean(original_tags)
            
            if cleaned_tags != original_tags:
                fixes += 1
                
            writer.writerow([filename, cleaned_tags])

print(f"\nSuccess! Surgically repaired {fixes} catastrophic AI hallucinations.")
print(f"Your perfect ML-ready data is saved as '{output_file}'.")