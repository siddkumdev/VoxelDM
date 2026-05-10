import cloudscraper
from bs4 import BeautifulSoup
import time
import os
import re
import random

# --- Configuration ---
PAGES_TO_SCRAPE = 35
BASE_CATALOG_URL = "https://abfielder.com/Products/BrowseProducts.php?page={}&sort=trending&game=minecraft&productType=1&tag=28"
DOMAIN = "https://abfielder.com"
SAVE_FOLDER = "../Downloaded_Schematics"
HISTORY_FILE = "../download_history.txt" # The ledger that tracks our progress

os.makedirs(SAVE_FOLDER, exist_ok=True)

scraper = cloudscraper.create_scraper(browser={
    'browser': 'firefox',
    'platform': 'windows',
    'desktop': True
})

# --- Helper Functions ---
def human_sleep(min_seconds, max_seconds):
    time.sleep(random.uniform(min_seconds, max_seconds))

def sanitize_filename(name):
    return re.sub(r'[\\/*?:"<>|]', "", name).strip()

def make_full_url(href):
    if href.startswith('http'): return href
    return DOMAIN.rstrip('/') + '/' + href.lstrip('/')

# --- State Management ---
def load_history():
    """Loads the list of successfully downloaded URLs."""
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r') as f:
            return set(f.read().splitlines())
    return set()

def mark_as_done(url):
    """Saves a URL to the ledger so we never scrape it again."""
    with open(HISTORY_FILE, 'a') as f:
        f.write(url + '\n')

# --- Core Scraper Logic ---
def get_product_links_from_catalog(page_number):
    url = BASE_CATALOG_URL.format(page_number)
    print(f"\n--- Scanning Catalog Page {page_number} ---")
    response = scraper.get(url)
    
    if response.status_code != 200 or "Just a moment..." in response.text:
        return "BLOCKED"

    soup = BeautifulSoup(response.text, 'html.parser')
    product_links = set()
    
    for a in soup.find_all('a', href=True):
        href = a['href']
        if "ProductDetails.php?id=" in href or "Product.php?id=" in href:
            product_links.add(make_full_url(href))
                
    return list(product_links)

def resolve_actual_download_link(thank_you_url):
    human_sleep(1.5, 3.0)
    response = scraper.get(thank_you_url)
    
    if 'text/html' not in response.headers.get('Content-Type', '').lower():
        return thank_you_url 
        
    html = response.text
    if "Just a moment..." in html or "challenges.cloudflare.com" in html:
        return "BLOCKED"
        
    soup = BeautifulSoup(html, 'html.parser')
    
    meta_refresh = soup.find('meta', attrs={'http-equiv': re.compile('refresh', re.I)})
    if meta_refresh and 'url=' in meta_refresh.get('content', '').lower():
        raw_url = re.search(r'url=(.*)', meta_refresh['content'], re.I)
        if raw_url: return make_full_url(raw_url.group(1).strip(" '\""))

    js_redirect = re.search(r'window\.location\.(?:href|replace|assign)\s*=?\s*["\']([^"\']+)["\']', html, re.I)
    if js_redirect: return make_full_url(js_redirect.group(1).strip())

    for a in soup.find_all('a', href=True):
        text = a.text.lower()
        if 'download' in text or 'click here' in text or 'manual' in text:
            return make_full_url(a['href'])

    return None

def extract_and_download_file(product_url):
    try:
        response = scraper.get(product_url)
        if "Just a moment..." in response.text: return "BLOCKED"
        if response.status_code != 200: return False
            
        soup = BeautifulSoup(response.text, 'html.parser')
        title_tag = soup.find('h1') or soup.find('h2')
        safe_title = sanitize_filename(title_tag.text.strip() if title_tag else "Unknown_Schematic")
        
        target_thank_you_link = fallback_link = None
        
        for a_tag in soup.find_all('a', href=True):
            href = a_tag['href']
            if "ProductDownloadThankYou.php" in href and "convert=" not in href.lower():
                parent_text = (a_tag.find_parent('div').text.lower() if a_tag.find_parent('div') else "")
                if ".litematic" in parent_text:
                    target_thank_you_link = make_full_url(href)
                    break 
                elif not fallback_link: 
                    fallback_link = make_full_url(href)
        
        final_endpoint = target_thank_you_link or fallback_link
        if not final_endpoint: return False

        real_file_link = resolve_actual_download_link(final_endpoint)
        if real_file_link == "BLOCKED": return "BLOCKED"
        if not real_file_link: return False

        print(f"Downloading: {safe_title}...")
        human_sleep(1.0, 2.5)
        file_response = scraper.get(real_file_link, stream=True)
        
        file_path = os.path.join(SAVE_FOLDER, f"{safe_title}.litematic")
        with open(file_path, 'wb') as f:
            for chunk in file_response.iter_content(chunk_size=8192):
                if chunk: f.write(chunk)
                
        with open(file_path, 'rb') as f:
            if b'<!DOCTYPE' in f.read(10) or b'<html' in f.read(10).lower():
                os.remove(file_path)
                return False
                
        print(f"    -> Saved successfully! ({os.path.getsize(file_path)} bytes)")
        return True

    except Exception as e:
        print(f"Error processing {product_url}: {e}")
        return False

# --- The Master Loop ---
def main():
    print(f"Starting Scraper. Saving to ./{SAVE_FOLDER}/")
    history = load_history()
    print(f"Loaded {len(history)} previously downloaded files from history.")
    
    current_page = 1
    block_cooldown_minutes = 15 # Start with a 15-minute wait if blocked

    while current_page <= PAGES_TO_SCRAPE:
        product_urls = get_product_links_from_catalog(current_page)
        
        if product_urls == "BLOCKED":
            print(f"\n🛑 Cloudflare Blocked Catalog Page {current_page}.")
            print(f"💤 Sleeping for {block_cooldown_minutes} minutes before retrying...")
            time.sleep(block_cooldown_minutes * 60)
            block_cooldown_minutes = min(block_cooldown_minutes * 2, 60) # Exponential backoff (max 1 hr)
            continue # Try the same page again
            
        print(f"Found {len(product_urls)} schematics on page {current_page}.")
        
        # Reset cooldown if we successfully loaded the page
        block_cooldown_minutes = 15 
        
        for p_url in product_urls:
            if p_url in history:
                print(f"[Skip] Already downloaded previously: {p_url.split('=')[-1]}")
                continue

            status = extract_and_download_file(p_url)
            
            if status == "BLOCKED":
                print(f"\n🛑 Cloudflare Blocked Download Link.")
                print(f"💤 Sleeping for {block_cooldown_minutes} minutes before retrying...")
                time.sleep(block_cooldown_minutes * 60)
                block_cooldown_minutes = min(block_cooldown_minutes * 2, 60)
                # Break out of the inner loop to re-evaluate the current page
                break 
                
            if status == True:
                mark_as_done(p_url)
                history.add(p_url)
                block_cooldown_minutes = 15 # Reset cooldown on success
                
            human_sleep(0.0, 120.0) 
            
        else:
            # If the inner for-loop finishes WITHOUT breaking (meaning no blocks), move to next page
            current_page += 1
            
    print(f"\n✅ Finished entirely! Reached page {PAGES_TO_SCRAPE}.")

if __name__ == "__main__":
    main()