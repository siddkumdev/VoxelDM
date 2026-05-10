from DrissionPage import ChromiumPage, ChromiumOptions
from bs4 import BeautifulSoup
import time
import os
import re
import json
import random

# --- Configuration ---
SAVE_FOLDER = os.path.abspath("Downloaded_Schematics_pmc")
HISTORY_FILE = "download_history_pcm.txt"

# --- Browser Setup ---
print("Launching Edge Browser to handle Cloudflare...")
options = ChromiumOptions()
options.set_browser_path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
options.set_argument('--mute-audio') 
# You can run this completely hidden in the background if you want by uncommenting the line below:
# options.headless() 
page = ChromiumPage(options)

# --- Helper Functions ---
def human_sleep(min_seconds, max_seconds):
    time.sleep(random.uniform(min_seconds, max_seconds))

def sanitize_filename(name):
    return re.sub(r'[\\/*?:"<>|]', "", name).strip()

def wait_for_cloudflare():
    if "Just a moment..." in page.title or "cloudflare" in page.title.lower():
        print("\n⏳ Cloudflare challenge detected! Waiting for it to pass...")
        page.wait.title_change('Just a moment...', timeout=60)
        time.sleep(2) 

def load_history():
    """Loads the list of successfully downloaded URLs."""
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r') as f:
            # Clean up the URLs and remove empty lines
            return [line.strip() for line in f.readlines() if line.strip()]
    return []

def scrape_metadata(url):
    try:
        page.get(url)
        wait_for_cloudflare()
            
        soup = BeautifulSoup(page.html, 'html.parser')
        
        # 1. Recreate the Exact Filename
        title_tag = soup.find('h1')
        fallback_title = url.strip('/').split('/')[-1]
        safe_title = sanitize_filename(title_tag.text.strip() if title_tag else fallback_title)
        
        json_path = os.path.join(SAVE_FOLDER, f"{safe_title}.json")
        
        if os.path.exists(json_path):
            print(f"[Skip] Metadata already exists for: {safe_title}")
            return
            
        print(f"Scraping metadata for: {safe_title}...")

        # 2. Extract the Description (Now with broader fallbacks)
        description_text = ""
        # r-text-block is PMC's most common ID for the main description body
        desc_div = soup.find('div', id='r-text-block') or soup.find('div', id='description') or soup.find('div', class_='text')
        
        if desc_div:
            raw_text = desc_div.get_text(separator='\n', strip=True)
            description_text = re.sub(r'\n{3,}', '\n\n', raw_text) 

        # 3. Extract PMC User Tags (Now properly catching the plural /projects/ URL)
        tags = []
        for tag_link in soup.find_all('a', href=True):
            href = tag_link['href'].lower()
            # Catching both plural and singular just to be perfectly safe
            if "/projects/tag/" in href or "/project/tag/" in href:
                tag_text = tag_link.text.strip().lower()
                if tag_text and tag_text not in tags:
                    tags.append(tag_text)

        # 4. Package it into a clean dictionary
        metadata = {
            "title": title_tag.text.strip() if title_tag else fallback_title,
            "url": url,
            "pmc_tags": tags,
            "description": description_text
        }
        
        # 5. Save as a Sidecar JSON file
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=4, ensure_ascii=False)
            
        print(f"    -> Saved {safe_title}.json successfully!")
        
    except Exception as e:
        print(f"Error processing {url}: {e}")
# --- The Master Loop ---
def main():
    print(f"Starting Metadata Retro-Scraper. Saving to {SAVE_FOLDER}")
    
    downloaded_urls = load_history()
    
    if not downloaded_urls:
        print("No URLs found in the history file. Are you sure the file path is correct?")
        return

    print(f"Loaded {len(downloaded_urls)} URLs from history.")
    
    for i, url in enumerate(downloaded_urls):
        print(f"\n[{i+1}/{len(downloaded_urls)}]")
        scrape_metadata(url)
        
        # Short sleep to not trigger Cloudflare rate limits
        human_sleep(1.0, 3.0)
            
    print("\n✅ Finished extracting all retroactive metadata!")
    page.quit()

if __name__ == "__main__":
    main()