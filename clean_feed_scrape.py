
import os
import time
import re
import requests
import pandas as pd
from bs4 import BeautifulSoup
from datetime import datetime, timedelta
from dateutil import parser as dateparser
from tqdm import tqdm

# ---------------- CONFIG ----------------
OUTPUT_DIR = "data"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "feed_price_multi_source.csv")

TARGET_PAGES = {
    "zeeshanagro": "https://zeeshanagro.com/poultry-feed-price-in-pakistan/",
    "pricesin": "https://pricesin.pk/poultry-feed-prices-in-pakistan/",
    "priceindex": "https://priceindex.pk/chicken-poultry-feed-price-pakistan/",
}

# Extended to 5 years (from 2020)
WAYBACK_FROM = datetime(2020, 1, 1)
WAYBACK_TO = datetime.utcnow()
WAYBACK_LIMIT = 3000  # More snapshots for 5 years
REQUEST_DELAY = 0.25

session = requests.Session()
session.headers.update({"User-Agent": "Mozilla/5.0 (FeedHistoryBot/1.0)"})

# ---------------- OFFICIAL FEED NAME MAPPING ----------------
# Based on Pakistan Poultry Association (PPA) standard feed numbers
OFFICIAL_FEED_MAPPING = {
    "11": "Layer Starter Chicks Crumbs",
    "12": "Layer Grower Crumbs",
    "13": "Layer Crumbs",
    "13-S": "Layer Cage Crumbs",
    "14": "Broiler Pre Starter Crumbs",
    "14-S": "Broiler Pre Starter Crumbs (Control)",
    "14-S1": "Broiler Grower Crumbs (Control)",
    "14-S2": "Broiler Finisher Crumbs (Control)",
    "14-S2 M": "Broiler Finisher Crumbs (Medicated)",
    "14-S3 M": "Broiler Finisher Crumbs",
    "15": "Broiler Finisher Crumbs",
    "16": "Breeder Starter Crumbs",
    "17": "Breeder Grower Crumbs",
    "18": "Pre Breeder Crumbs",
    "19": "Breeder Crumbs",
}

# Reverse mapping: full name -> feed number
REVERSE_FEED_MAPPING = {v.lower(): k for k, v in OFFICIAL_FEED_MAPPING.items()}

# ---------------- HELPERS ----------------
def extract_date_from_html(html_text):
    """Try to extract date from page content"""
    if not html_text:
        return None
    
    patterns = [
        r'updated[:\s]+(\d{1,2}(?:st|nd|rd|th)?\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{4})',
        r'today\s+(\w+\s+\d{1,2},?\s+\d{4})',
        r'date[:\s]+(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
        r'(\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{4})',
        r'(\d{4}[-/]\d{1,2}[-/]\d{1,2})',
    ]
    
    text = html_text[:15000].lower()
    
    for pat in patterns:
        match = re.search(pat, text, re.IGNORECASE)
        if match:
            try:
                date_str = match.group(1)
                dt = dateparser.parse(date_str, fuzzy=True)
                if dt and 2015 <= dt.year <= 2026:
                    return dt.date()
            except:
                continue
    return None

def wayback_snapshots(url, from_dt, to_dt, limit=1000):
    """Query Wayback CDX API and return unique-digest snapshots"""
    base = "http://web.archive.org/cdx/search/cdx"
    params = {
        "url": url,
        "from": from_dt.strftime("%Y%m%d"),
        "to": to_dt.strftime("%Y%m%d"),
        "output": "json",
        "filter": "statuscode:200",
        "collapse": "digest",
        "limit": limit
    }
    try:
        r = session.get(base, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        if len(data) < 2:
            return []
        header = data[0]
        rows = data[1:]
        snaps = []
        for row in rows:
            rec = dict(zip(header, row))
            ts = rec.get("timestamp")
            try:
                rec["timestamp_dt"] = datetime.strptime(ts, "%Y%m%d%H%M%S").date()
            except:
                rec["timestamp_dt"] = None
            rec["archive_url"] = f"https://web.archive.org/web/{rec.get('timestamp')}/{rec.get('original')}"
            snaps.append(rec)
        return snaps
    except Exception as e:
        print(f"Wayback query failed: {e}")
        return []

def download_text(url):
    try:
        r = session.get(url, timeout=30)
        r.raise_for_status()
        return r.text
    except Exception:
        return None

def parse_tables_from_html(html_text):
    """Extract pandas DataFrames from HTML tables"""
    dfs = []
    if not html_text:
        return dfs
    soup = BeautifulSoup(html_text, "lxml")
    tables = soup.find_all("table")
    for t in tables:
        try:
            df = pd.read_html(str(t))[0]
            if df.shape[0] > 0 and df.shape[1] > 0:
                dfs.append(df)
        except Exception:
            continue
    return dfs

def clean_price_token(token):
    """Return numeric price if token contains PKR/number, else None"""
    if token is None or pd.isna(token):
        return None
    s = str(token)
    s = re.sub(r'[,\u200b\s]', '', s)
    s = re.sub(r'(PKR|pkr|Rs\.?|rs\.?)', '', s, flags=re.IGNORECASE)
    s = s.strip()
    m = re.search(r'([0-9]{3,6}(?:\.\d+)?)', s)
    if m:
        num = m.group(1)
        try:
            return float(num) if '.' in num else int(num)
        except:
            return None
    return None

def extract_feed_number(text):
    """Extract feed number from text (e.g., '14-S2 M', '11', '13-S')"""
    if not text or pd.isna(text):
        return None
    
    s = str(text).strip().upper()
    
    # Pattern to match feed numbers: 11-19, with optional -S, -S1, -S2, -S3, and optional M
    patterns = [
        r'\b(1[1-9](?:-S\d?\s*M?)?)\b',  # Matches 11-19 with optional -S variants
        r'\b(1[1-9])\b',  # Just the number
    ]
    
    for pat in patterns:
        match = re.search(pat, s)
        if match:
            feed_num = match.group(1).strip()
            # Normalize spacing around M
            feed_num = re.sub(r'\s+M', ' M', feed_num)
            return feed_num
    
    return None

def standardize_feed_name(raw_name):
    """
    Standardize feed name to official format
    Returns: (feed_number, full_name) tuple
    """
    if not raw_name or pd.isna(raw_name):
        return None, None
    
    raw_lower = str(raw_name).lower().strip()
    
    # First, try to extract feed number from the text
    feed_num = extract_feed_number(raw_name)
    
    if feed_num:
        # We found a feed number, return it with official name
        official_name = OFFICIAL_FEED_MAPPING.get(feed_num, f"Feed {feed_num}")
        return feed_num, official_name
    
    # If no number found, try reverse mapping from full name
    for official_lower, number in REVERSE_FEED_MAPPING.items():
        if official_lower in raw_lower or raw_lower in official_lower:
            return number, OFFICIAL_FEED_MAPPING[number]
    
    # Last resort: if it looks like a valid feed name, keep it
    # but don't assign a number
    if any(word in raw_lower for word in ['layer', 'broiler', 'breeder', 'crumb', 'feed']):
        return None, raw_name.strip()
    
    return None, None

def normalize_dataframe(df, snapshot_date=None, html_content=None):
    """Extract feed names and prices from table, return canonical rows"""
    rows = []
    if df is None or df.empty:
        return rows

    # Standardize column names
    orig_cols = list(df.columns)
    cols_lower = [str(c).lower() for c in orig_cols]

    # Find relevant columns
    name_col = None
    number_col = None
    price_cols = []
    date_col = None

    for i, c in enumerate(cols_lower):
        # Feed number column
        if any(k in c for k in ("feed no", "number", "no.", "no ")):
            if "feed" in c or c.strip() in ["no", "no.", "number"]:
                number_col = orig_cols[i]
        # Feed name/type column
        if any(k in c for k in ("feed type", "type", "poultry feed", "feed name")):
            name_col = orig_cols[i]
        # Price columns (prefer max rate, then 50kg price)
        if any(k in c for k in ("max", "maximum")):
            price_cols.insert(0, orig_cols[i])  # Prioritize max rate
        elif any(k in c for k in ("50kg", "50 kg", "bag", "price", "rate", "pkr", "rs")):
            if "min" not in c:
                price_cols.append(orig_cols[i])
        # Date column
        if any(k in c for k in ("updated", "date")):
            date_col = orig_cols[i]

    # Fallback column detection
    if not number_col and not name_col:
        name_col = orig_cols[0]
    if not price_cols and len(orig_cols) > 1:
        for c in orig_cols[-3:]:
            if df[c].dtype in ['int64', 'float64', 'object']:
                price_cols.append(c)
                break

    # Determine date for this table
    table_date = None
    
    if date_col and date_col in df.columns:
        for val in df[date_col].dropna().head(5):
            try:
                table_date = pd.to_datetime(val).date()
                break
            except:
                continue
    
    if not table_date and snapshot_date:
        table_date = snapshot_date
    
    if not table_date and html_content:
        table_date = extract_date_from_html(html_content)
    
    if not table_date:
        table_date = datetime.utcnow().date()

    # Process rows
    for _, r in df.iterrows():
        # Get feed number and name
        feed_number = None
        feed_name = None
        
        if number_col and number_col in df.columns:
            feed_number = extract_feed_number(r.get(number_col))
        
        if name_col and name_col in df.columns:
            raw_name = r.get(name_col)
            num, name = standardize_feed_name(raw_name)
            if num:
                feed_number = num
            if name:
                feed_name = name
        
        # If we only have number column, get official name
        if feed_number and not feed_name:
            feed_name = OFFICIAL_FEED_MAPPING.get(feed_number, f"Feed {feed_number}")
        
        # Skip invalid rows
        if not feed_number and not feed_name:
            continue
        
        # Create display name: "11 - Layer Starter Chicks Crumbs"
        if feed_number and feed_name:
            display_name = f"{feed_number} - {feed_name}"
        elif feed_number:
            display_name = feed_number
        else:
            display_name = feed_name
        
        # Skip header-like rows
        if display_name.lower() in ['feed', 'type', 'poultry', 'product', 'nan', 'no', 'number']:
            continue
        
        # Extract price (take first valid price found)
        price = None
        for pc in price_cols:
            val = clean_price_token(r.get(pc))
            if val and 1000 <= val <= 20000:
                price = val
                break
        
        # Only add rows with valid prices
        if price:
            rows.append({
                "date": table_date,
                "feed_number": feed_number if feed_number else "",
                "feed_name": display_name,
                "price_50kg_rs": price
            })

    return rows

# ---------------- WAYBACK RECONSTRUCTION ----------------
def reconstruct_wayback_for_page(source_name, page_url, from_dt, to_dt, limit=WAYBACK_LIMIT):
    print(f"\n[*] Wayback: {source_name} -> {page_url}")
    snaps = wayback_snapshots(page_url, from_dt, to_dt, limit=limit)
    if not snaps:
        print("  No Wayback snapshots found.")
        return []

    # Sample snapshots: one per month to reduce redundancy
    snaps_by_month = {}
    for s in snaps:
        ts = s.get("timestamp")
        if not ts:
            continue
        month = ts[:6]  # YYYYMM
        if month not in snaps_by_month:
            snaps_by_month[month] = s

    to_scan = sorted(snaps_by_month.values(), key=lambda x: x.get("timestamp", ""))
    print(f"  Found {len(to_scan)} monthly snapshots to scan.")

    rows = []
    for s in tqdm(to_scan, desc=f"wayback {source_name}", leave=False):
        archive_url = s.get("archive_url")
        snapshot_date = s.get("timestamp_dt")
        html = download_text(archive_url)
        if not html:
            time.sleep(REQUEST_DELAY)
            continue
        
        dfs = parse_tables_from_html(html)
        for df in dfs:
            try:
                new_rows = normalize_dataframe(df, snapshot_date, html)
                rows.extend(new_rows)
            except Exception:
                continue
        time.sleep(REQUEST_DELAY)
    
    return rows

# ---------------- LIVE SCRAPE ----------------
def scrape_live_pages(targets):
    rows = []
    for name, url in targets.items():
        print(f"\n[*] Live scrape: {name} -> {url}")
        html = download_text(url)
        if not html:
            print("  Failed to fetch live page.")
            continue
        
        dfs = parse_tables_from_html(html)
        if not dfs:
            print("  No tables on live page.")
            continue
        
        current_date = datetime.utcnow().date()
        
        for df in dfs:
            try:
                new_rows = normalize_dataframe(df, current_date, html)
                rows.extend(new_rows)
            except Exception:
                continue
        time.sleep(REQUEST_DELAY)
    
    return rows

# ---------------- SAVE & DEDUPE ----------------
def save_and_dedupe(rows, out_file):
    if not rows:
        print("No rows extracted.")
        return None
    
    df = pd.DataFrame(rows)
    
    # Ensure date is proper date type
    df['date'] = pd.to_datetime(df['date'], errors='coerce').dt.date
    
    # Remove rows with no date
    df = df.dropna(subset=['date'])
    
    # Filter valid prices
    df = df[df['price_50kg_rs'].apply(lambda x: isinstance(x, (int, float)) and 1000 <= x <= 20000)]
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Merge with existing data
    if os.path.exists(out_file):
        try:
            old = pd.read_csv(out_file)
            old['date'] = pd.to_datetime(old['date'], errors='coerce').dt.date
            combined = pd.concat([old, df], ignore_index=True)
        except:
            combined = df
    else:
        combined = df
    
    # Dedupe: keep one entry per date/feed_name combination (keep highest price)
    combined = combined.sort_values('price_50kg_rs', ascending=False)
    combined.drop_duplicates(subset=['date', 'feed_name'], keep='first', inplace=True)
    
    # Sort by date and feed name
    combined.sort_values(['date', 'feed_number', 'feed_name'], inplace=True)
    
    # Save
    combined.to_csv(out_file, index=False, date_format='%Y-%m-%d')
    print(f"\nSaved {len(combined)} rows to {out_file}")
    
    return combined

# ---------------- MAIN ----------------
def main():
    print("=== Multi-source feed price scraper (5-YEAR VERSION) ===")
    print(f"Collection period: {WAYBACK_FROM.date()} to {datetime.utcnow().date()}")

    # 1) Reconstruct via Wayback (5 years)
    wayback_rows_all = []
    for name, url in TARGET_PAGES.items():
        wayback_rows = reconstruct_wayback_for_page(name, url, WAYBACK_FROM, WAYBACK_TO, limit=WAYBACK_LIMIT)
        wayback_rows_all.extend(wayback_rows)

    print(f"\nWayback total rows: {len(wayback_rows_all)}")

    # 2) Live scrape
    live_rows = scrape_live_pages(TARGET_PAGES)
    print(f"\nLive scrape rows: {len(live_rows)}")

    # 3) Combine & save
    all_rows = wayback_rows_all + live_rows
    result = save_and_dedupe(all_rows, OUTPUT_FILE)
    
    if result is not None:
        print("\n=== RESULTS SUMMARY ===")
        print(f"Total unique records: {len(result)}")
        print(f"Date range: {result['date'].min()} to {result['date'].max()}")
        print(f"Unique feed types: {result['feed_name'].nunique()}")
        print(f"\nFeed types found: {sorted(result['feed_name'].unique())}")
        print("\nLatest 20 entries:")
        print(result.tail(20).to_string(index=False))
        
        # Show distribution by year
        result_with_year = result.copy()
        result_with_year['year'] = pd.to_datetime(result_with_year['date']).dt.year
        print("\n=== Records by Year ===")
        print(result_with_year.groupby('year').size())

if __name__ == '__main__':
    main()