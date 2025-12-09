#!/usr/bin/env python3
"""
feed_price_multi_source.py
- Scrape live HTML tables from multiple poultry feed aggregator pages (no images).
- Reconstruct historical tables via Wayback Machine (CDX API).
- Normalize numeric PKR values and save combined CSV: data/feed_price_multi_source.csv

Requirements:
pip install requests pandas beautifulsoup4 lxml python-dateutil tqdm
(No Tesseract / no PIL — images explicitly excluded.)
"""

import os
import time
import json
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

# Primary target pages (aggregators & likely table pages)
TARGET_PAGES = {
    "zeeshanagro": "https://zeeshanagro.com/poultry-feed-price-in-pakistan/",
    "pricesin": "https://pricesin.pk/poultry-feed-prices-in-pakistan/",
    "priceindex": "https://priceindex.pk/chicken-poultry-feed-price-pakistan/",
    # you can add more feed mill direct pages here if they contain tables
    # e.g. "pakpoultry": "https://www.pakpoultry.com/feed-prices/"
}

# Wayback time window (adjust to your needs)
WAYBACK_FROM = datetime.utcnow() - timedelta(days=365 * 6)  # scan last 6 years
WAYBACK_TO = datetime.utcnow()

# Controls
WAYBACK_LIMIT = 2000     # safety cap for CDX results
REQUEST_DELAY = 0.25     # polite delay between downloads

# HTTP session
session = requests.Session()
session.headers.update({"User-Agent": "Mozilla/5.0 (FeedHistoryBot/1.0)"})

# ---------------- HELPERS ----------------
def wayback_snapshots(url, from_dt, to_dt, limit=1000):
    """Query Wayback CDX API and return unique-digest snapshots (as dicts)."""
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
                rec["timestamp_dt"] = datetime.strptime(ts, "%Y%m%d%H%M%S")
            except:
                rec["timestamp_dt"] = None
            rec["archive_url"] = f"https://web.archive.org/web/{rec.get('timestamp')}/{rec.get('original')}"
            snaps.append(rec)
        return snaps
    except Exception as e:
        print("Wayback query failed:", e)
        return []

def download_text(url):
    try:
        r = session.get(url, timeout=30)
        r.raise_for_status()
        return r.text
    except Exception as e:
        # silent fail; return None
        return None

def parse_tables_from_html(html_text):
    """Extract pandas DataFrames from HTML tables on page."""
    dfs = []
    if not html_text:
        return dfs
    soup = BeautifulSoup(html_text, "lxml")
    tables = soup.find_all("table")
    for t in tables:
        try:
            # pandas.read_html prefers a file-like object for literal html in future versions,
            # but this still works for now.
            df = pd.read_html(str(t))[0]
            # drop completely empty rows and reset index
            df = df.dropna(how='all').reset_index(drop=True)
            # drop completely empty tables
            if df.shape[0] > 0 and df.shape[1] > 0:
                dfs.append(df)
        except Exception:
            continue
    return dfs

def clean_price_token(token):
    """Return numeric price if token contains PKR/number, else None."""
    if token is None:
        return None
    s = str(token)
    # remove common words, commas, PKR, Rs, etc.
    s = re.sub(r'[,\u200b]', '', s)  # remove commas and weird spaces
    s = re.sub(r'(PKR|pkr|Rs\.?|rs\.?)', '', s)
    s = s.strip()
    m = re.search(r'([0-9]{3,6}(?:\.\d+)?)', s)
    if m:
        num = m.group(1)
        try:
            if '.' in num:
                return float(num)
            else:
                return int(num)
        except:
            return None
    return None

def normalize_dataframe(df, source_name, snapshot_dt=None, is_live=False):
    """Heuristic mapping: find feed name column and one-or-more price columns.
       Returns list of canonical rows (dicts)."""
    rows = []
    if df is None or df.empty:
        return rows

    # standardize column names to strings
    orig_cols = list(df.columns)
    cols_lower = [str(c).lower() for c in orig_cols]

    # heuristics for columns
    name_col = None
    potential_price_cols = []

    for i, c in enumerate(cols_lower):
        # IMPROVED: Look for feed name columns first
        if any(k in c for k in ("feed", "poultry", "type", "product", "ration", "feed type", "name", "item")):
            if name_col is None:  # take first match
                name_col = orig_cols[i]
        if re.search(r'50\s?kg|50kg|bag|per 50', c) or any(k in c for k in ("price","rate","max","min","pkr","rs")):
            potential_price_cols.append(orig_cols[i])

    # fallback heuristics
    if name_col is None:
        # IMPROVED: First text/object column that contains actual text (not just numbers)
        for c in orig_cols:
            if df[c].dtype == object:
                # Check if column has mostly text content (not just numbers)
                sample_vals = df[c].astype(str).head(5).tolist()
                has_text = any(re.search(r'[a-zA-Z]{3,}', str(v)) for v in sample_vals)
                if has_text:
                    name_col = c
                    break
        
        # If still not found, take first column as last resort
        if name_col is None and len(orig_cols) > 0:
            name_col = orig_cols[0]
    
    if not potential_price_cols:
        # choose first numeric-like column
        for c in orig_cols:
            sample = " ".join(df[c].astype(str).head(8).tolist())
            if re.search(r'\b[0-9]{3,6}\b', sample):
                potential_price_cols.append(c)
                break

    # iterate through rows
    for _, r in df.iterrows():
        feed_name = str(r.get(name_col, "")).strip() if name_col in df.columns else ""
        
        # IMPROVED: Skip rows where feed_name is just a number or empty
        if not feed_name or re.match(r'^\d+$', feed_name):
            continue
        
        # Clean up feed_name
        feed_name = re.sub(r'\s+', ' ', feed_name)  # normalize whitespace
        
        # determine snapshot date for this row
        if is_live:
            # For live scrapes, always use current time, ignore any table dates
            row_date = datetime.utcnow()
        else:
            # For Wayback, use snapshot date
            row_date = snapshot_dt

        # extract price candidates for this row
        prices_found = []
        for pc in potential_price_cols:
            raw = r.get(pc, "")
            val = clean_price_token(raw)
            if val is not None:
                prices_found.append(val)

        if prices_found:
            # SIMPLIFIED: Just take the first valid price found
            rows.append({
                "date": row_date.isoformat() if row_date is not None else "",
                "source": source_name,
                "feed_name": feed_name,
                "price_50kg_rs": prices_found[0]
            })

    return rows

# ---------------- WAYBACK RECONSTRUCTION ----------------
def reconstruct_wayback_for_page(source_name, page_url, from_dt, to_dt, limit=WAYBACK_LIMIT):
    print(f"\n[*] Wayback: {source_name} -> {page_url}")
    snaps = wayback_snapshots(page_url, from_dt, to_dt, limit=limit)
    if not snaps:
        print("  No Wayback snapshots found.")
        return []

    # reduce to one snapshot per day (keep earliest) to avoid massive duplicates
    snaps_by_day = {}
    for s in snaps:
        ts = s.get("timestamp")
        if not ts:
            continue
        day = ts[:8]
        if day not in snaps_by_day:
            snaps_by_day[day] = s

    to_scan = sorted(snaps_by_day.values(), key=lambda x: x.get("timestamp"))
    print(f"  Found {len(to_scan)} daily snapshots to scan.")

    rows = []
    for s in tqdm(to_scan, desc=f"wayback {source_name}", leave=False):
        archive_url = s.get("archive_url")
        snapshot_dt = s.get("timestamp_dt")
        html = download_text(archive_url)
        if not html:
            time.sleep(REQUEST_DELAY)
            continue
        dfs = parse_tables_from_html(html)
        for df in dfs:
            try:
                new_rows = normalize_dataframe(df, source_name, snapshot_dt, is_live=False)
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
        for df in dfs:
            try:
                new_rows = normalize_dataframe(df, name, datetime.utcnow(), is_live=True)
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
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    # drop rows with invalid dates or future dates
    now = datetime.utcnow()
    df = df.dropna(subset=['date'])
    df = df[df['date'] <= now]  # remove future dates
    # filter only plausible numeric prices
    df_valid = df[df['price_50kg_rs'].apply(lambda x: isinstance(x,(int,float)) and 1000 <= x <= 20000)]
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if os.path.exists(out_file):
        old = pd.read_csv(out_file, parse_dates=['date'])
        combined = pd.concat([old, df_valid], ignore_index=True)
    else:
        combined = df_valid

    # dedupe: use date (day), source, feed_name, price
    combined['date_day'] = combined['date'].dt.date
    combined.drop_duplicates(subset=['date_day','source','feed_name','price_50kg_rs'], inplace=True)
    combined.sort_values(['date','source','feed_name'], inplace=True)
    combined.drop(columns=['date_day'], inplace=True, errors='ignore')
    combined.to_csv(out_file, index=False)
    print(f"\nSaved {len(combined)} rows to {out_file}")
    return combined

# ---------------- MAIN ----------------
def main():
    print("=== Multi-source feed price scraper (no images) ===")

    # 1) reconstruct via Wayback for each target page
    wayback_rows_all = []
    for name, url in TARGET_PAGES.items():
        wayback_rows = reconstruct_wayback_for_page(name, url, WAYBACK_FROM, WAYBACK_TO, limit=WAYBACK_LIMIT)
        wayback_rows_all.extend(wayback_rows)

    print(f"\nWayback total rows: {len(wayback_rows_all)}")

    # 2) live scrape now
    live_rows = scrape_live_pages(TARGET_PAGES)
    print(f"\nLive scrape rows: {len(live_rows)}")

    # 3) combine & save
    all_rows = wayback_rows_all + live_rows
    result = save_and_dedupe(all_rows, OUTPUT_FILE)
    if result is not None:
        print("\nLatest sample:")
        print(result.tail(20).to_string(index=False))

if __name__ == '__main__':
    main()
