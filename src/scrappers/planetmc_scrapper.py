from DrissionPage import ChromiumPage, ChromiumOptions
from curl_cffi import requests as curl_requests
from bs4 import BeautifulSoup
import time
import os
import re
import random
import zipfile
import shutil

# --- Configuration ---
START_YEAR = 2025
END_YEAR = 2020
START_PAGE = 7  # <--- Change this to resume from a specific page in the START_YEAR
PAGES_TO_SCRAPE_PER_YEAR = 25

BASE_CATALOG_URL = "https://www.planetminecraft.com/projects/tag/house/?order=order_downloads&time_machine=y-{year}&platform=1&monetization=0&share=schematic&p={page}"
DOMAIN = "https://www.planetminecraft.com"
SAVE_FOLDER = os.path.abspath("Downloaded_Schematics_pmc")
HISTORY_FILE = "download_history_pcm.txt"

os.makedirs(SAVE_FOLDER, exist_ok=True)

# --- Browser & Downloader Setup ---
print("Launching Edge Browser to handle Cloudflare...")
options = ChromiumOptions()
options.set_browser_path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
options.set_argument('--mute-audio') 
page = ChromiumPage(options)

print("Initializing curl_cffi background downloader...")
dl_client = curl_requests.Session(impersonate="edge101") 

# --- Helper Functions ---
def human_sleep(min_seconds, max_seconds):
    time.sleep(random.uniform(min_seconds, max_seconds))

def sanitize_filename(name):
    return re.sub(r'[\\/*?:"<>|]', "", name).strip()

def make_full_url(href):
    if href.startswith('http'): return href
    return DOMAIN.rstrip('/') + '/' + href.lstrip('/')

def wait_for_cloudflare():
    if "Just a moment..." in page.title or "cloudflare" in page.title.lower():
        print("\n⏳ Cloudflare challenge detected! Waiting for it to pass...")
        page.wait.title_change('Just a moment...', timeout=60)
        time.sleep(2) 

def sync_browser_data_to_downloader():
    dl_client.cookies.clear()
    raw_cookies = page.cookies()
    
    cookie_dict = {}
    if isinstance(raw_cookies, list):
        for cookie in raw_cookies:
            if 'name' in cookie and 'value' in cookie:
                cookie_dict[cookie['name']] = cookie['value']
    elif isinstance(raw_cookies, dict):
        cookie_dict = raw_cookies

    dl_client.cookies.update(cookie_dict)
    
    user_agent = page.run_js("return navigator.userAgent;")
    dl_client.headers.update({
        "User-Agent": user_agent,
        "Referer": page.url 
    })

def extract_schematics_from_world(zip_path, safe_title):
    temp_dir = os.path.join(SAVE_FOLDER, f"temp_{safe_title}_{random.randint(1000,9999)}")
    os.makedirs(temp_dir, exist_ok=True)
    found_count = 0
    target_extensions = ['.schematic', '.litematic', '.nbt', '.blueprint']

    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(temp_dir)

        for root, _, files in os.walk(temp_dir):
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in target_extensions:
                    found_count += 1
                    source_path = os.path.join(root, file)
                    
                    new_name = f"{safe_title}_{found_count}{ext}" if found_count > 1 else f"{safe_title}{ext}"
                    dest_path = os.path.join(SAVE_FOLDER, new_name)

                    shutil.move(source_path, dest_path)
                    print(f"    -> Found and extracted {ext} from world folder!")
                    
    except zipfile.BadZipFile:
        print("    -> Error: Downloaded file was not a valid ZIP archive.")
    except Exception as e:
        print(f"    -> Error parsing world zip: {e}")

    shutil.rmtree(temp_dir, ignore_errors=True)
    return found_count > 0

# --- State Management ---
def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r') as f:
            return set(f.read().splitlines())
    return set()

def mark_as_done(url):
    with open(HISTORY_FILE, 'a') as f:
        f.write(url + '\n')

# --- Core Scraper Logic ---
def get_product_links_from_catalog(page_number, year):
    url = BASE_CATALOG_URL.format(year=year, page=page_number)
    print(f"\n--- Scanning Year {year} | Page {page_number} ---")
    
    page.get(url)
    wait_for_cloudflare()
    
    try:
        page.wait.eles_loaded('xpath=//a[contains(@href, "/project/")]', timeout=15)
    except:
        pass 
        
    time.sleep(2) 
    
    soup = BeautifulSoup(page.html, 'html.parser')
    product_links = set()
    
    for a in soup.find_all('a', href=True):
        href = a['href']
        if re.match(r'^/project/[^/]+/?$', href) and "tag/" not in href:
            product_links.add(make_full_url(href))
                
    return list(product_links)

def extract_and_download_file(product_url):
    try:
        page.get(product_url)
        wait_for_cloudflare()
            
        soup = BeautifulSoup(page.html, 'html.parser')
        
        title_tag = soup.find('h1')
        fallback_title = product_url.strip('/').split('/')[-1]
        safe_title = sanitize_filename(title_tag.text.strip() if title_tag else fallback_title)
        
        target_download_link = None
        link_type = None 
        
        # Priority 1: Direct Schematic Links
        for a_tag in soup.find_all('a', href=True):
            href = a_tag['href'].lower()
            if any(ext in href for ext in ["/download/schematic", "/download/litematic", "/download/nbt", "/download/blueprint"]):
                target_download_link = make_full_url(a_tag['href'])
                link_type = "schematic"
                break 
        
        # Priority 2: World Save Links & Button Text Matching
        if not target_download_link:
            for a_tag in soup.find_all('a', href=True):
                href = a_tag['href'].lower()
                text = a_tag.text.strip().lower()
                
                if "/download/world_save" in href or "/download/map" in href or text == "download minecraft map":
                    target_download_link = make_full_url(a_tag['href'])
                    link_type = "world"
                    break
                    
        # Priority 3: External Mirrors & Direct Third-Party Links
        if not target_download_link:
            for a_tag in soup.find_all('a', href=True):
                href = a_tag['href'].lower()
                if "/download/mirror" in href or "mediafire.com" in href:
                    target_download_link = make_full_url(a_tag['href'])
                    link_type = "external"
                    break

        if not target_download_link:
            print(f"[{safe_title}] No viable downloads found (Schematic, World, or Mirror). Skipping.")
            return False

        print(f"Downloading: {safe_title} (Source: {link_type})...")
        sync_browser_data_to_downloader()
        
        file_response = dl_client.get(target_download_link, stream=True, allow_redirects=True)
        final_url = file_response.url
        
        # --- MEDIAFIRE HANDLING ---
        if "mediafire.com/file" in final_url:
            print("    -> Detected Mediafire. Extracting direct link...")
            mf_soup = BeautifulSoup(file_response.text, 'html.parser')
            download_btn = mf_soup.find('a', id='downloadButton')
            
            if download_btn and download_btn.has_attr('href'):
                real_mf_link = download_btn['href']
                file_response = dl_client.get(real_mf_link, stream=True, allow_redirects=True)
            else:
                print("    -> Failed to find the Mediafire download button. Skipping.")
                return False
        # ---------------------------
        
        if file_response.status_code in [403, 503] or "Just a moment..." in file_response.text:
            print(f"    -> Blocked during background transfer (Status {file_response.status_code}).")
            return False
            
        content_type = file_response.headers.get('Content-Type', '').lower()
        if 'text/html' in content_type:
            print(f"    -> Link led to a generic HTML/Patreon/Ad page instead of a file. Skipping.")
            return False

        ext = ""
        cd_header = file_response.headers.get('Content-Disposition', '')
        if 'filename=' in cd_header:
            match = re.search(r'filename="?([^";]+)"?', cd_header)
            if match:
                extracted_ext = os.path.splitext(match.group(1))[1]
                if extracted_ext: ext = extracted_ext.lower()
        
        if not ext: 
            ext = ".zip" if link_type == "world" else ".schematic"
        
        file_path = os.path.join(SAVE_FOLDER, f"{safe_title}{ext}")
        
        with open(file_path, 'wb') as f:
            for chunk in file_response.iter_content(chunk_size=8192):
                if chunk: f.write(chunk)
                
        with open(file_path, 'rb') as f:
            head = f.read(15).lower()
            if b'<!doctype' in head or b'<html' in head:
                os.remove(file_path)
                print("    -> File was actually an HTML error page. Deleted.")
                return False
                
        # --- WORLD SAVE PROCESSING ---
        if ext == '.zip' or ext == '.rar':
            print(f"    -> Analyzing downloaded {ext} archive...")
            found_schematics = extract_schematics_from_world(file_path, safe_title)
            
            os.remove(file_path)
            
            if not found_schematics:
                print("    -> No schematic/nbt files were found inside the world save. Discarded.")
                return False
            return True
        # -----------------------------
        
        print(f"    -> Saved successfully! ({os.path.getsize(file_path)} bytes) as {ext}")
        return True

    except Exception as e:
        print(f"Error processing {product_url}: {e}")
        return False

# --- The Master Loop ---
def main():
    print(f"Starting Scraper. Saving to {SAVE_FOLDER}")
    history = load_history()
    print(f"Loaded {len(history)} previously downloaded files from history.")
    
    for current_year in range(START_YEAR, END_YEAR - 1, -1):
        print(f"\n==============================================")
        print(f"🚀 INITIATING SCRAPE FOR YEAR: {current_year}")
        print(f"==============================================")
        
        # --- THE RESUME LOGIC ---
        # If we are starting the first year, use the START_PAGE. Otherwise, start at 1.
        if current_year == START_YEAR:
            current_page = START_PAGE
        else:
            current_page = 1
        # ------------------------

        while current_page <= PAGES_TO_SCRAPE_PER_YEAR:
            product_urls = get_product_links_from_catalog(current_page, current_year)
            
            if not product_urls:
                print(f"No more projects found on page {current_page}. Moving to next year.")
                break 
                
            print(f"Found {len(product_urls)} projects on page {current_page}.")
            
            for p_url in product_urls:
                if p_url in history:
                    print(f"[Skip] Already downloaded previously: {p_url.split('/')[-2]}")
                    continue

                status = extract_and_download_file(p_url)
                    
                if status == True:
                    mark_as_done(p_url)
                    history.add(p_url)
                    
                human_sleep(2.0, 4.0) 
                
            current_page += 1
            
    print("\n✅ Finished entirely! Reached the end of the year timeline.")
    page.quit()

if __name__ == "__main__":
    main()