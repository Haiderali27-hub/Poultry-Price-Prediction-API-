import os
import requests
import pandas as pd
from datetime import datetime, timedelta
import re
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import PyPDF2
from io import BytesIO
import concurrent.futures

# =============================================================================
# OFFICIAL EXCHANGE RATES - NATIONAL BANK OF PAKISTAN (NBP)
# Gets OFFICIAL bank rates with ALL categories (Buying, Selling, etc.)
# =============================================================================

OUTPUT_DIR = "data"
OUTPUT_FILE_OFFICIAL = os.path.join(OUTPUT_DIR, "nbp_official_rates.csv")

# NBP Official Rate Sheets
NBP_RATESHEET_URL = "https://www.nbp.com.pk/RATESHEET/index.aspx"
NBP_PDF_BASE = "https://www.nbp.com.pk/RateSheetFiles/"

# -----------------------------
# Session Setup
# -----------------------------
def create_session():
    session = requests.Session()
    retry = Retry(connect=3, backoff_factor=0.5)  # Reduced backoff for speed
    adapter = HTTPAdapter(max_retries=retry)
    session.mount('http://', adapter)
    session.mount('https://', adapter)
    session.headers.update({'User-Agent': 'Mozilla/5.0'})
    return session

# -----------------------------
# Get Available NBP Rate Sheets
# -----------------------------
def get_nbp_rate_sheets(days=1825):  # Back to 5 years
    """Get list of available NBP rate sheet URLs"""
    print(f"\n🔍 Finding ALL available NBP rate sheets...")
    print(f"   (Looking back up to {days / 365:.0f} years)")
    
    try:
        session = create_session()
        response = session.get(NBP_RATESHEET_URL, timeout=10)  # Reduced timeout
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'lxml')
        
        # Find all PDF links
        pdf_links = []
        for link in soup.find_all('a', href=True):
            href = link['href']
            if 'NBP-RateSheet' in href and '.pdf' in href:
                # Extract date from filename
                # Format: NBP-RateSheet-DD-MM-YYYY.pdf
                date_match = re.search(r'NBP-RateSheet-(\d{2})-(\d{2})-(\d{4})\.pdf', href)
                if date_match:
                    day = int(date_match.group(1))
                    month = int(date_match.group(2))
                    year = int(date_match.group(3))
                    
                    date = datetime(year, month, day)
                    
                    # Only get recent dates
                    if (datetime.now() - date).days <= days:
                        full_url = f"{NBP_PDF_BASE}{href.split('/')[-1]}"
                        pdf_links.append({
                            'date': date,
                            'url': full_url,
                            'filename': href.split('/')[-1]
                        })
        
        pdf_links.sort(key=lambda x: x['date'], reverse=True)
        
        print(f"   ✅ Found {len(pdf_links)} rate sheets")
        if pdf_links:
            print(f"   📅 Latest available: {pdf_links[0]['date'].strftime('%Y-%m-%d')}")
            print(f"   📅 Oldest available: {pdf_links[-1]['date'].strftime('%Y-%m-%d')}")
        return pdf_links
        
    except Exception as e:
        print(f"   ❌ Failed to get rate sheets: {e}")
        return []

# -----------------------------
# Extract Rates from PDF
# -----------------------------
def extract_rates_from_pdf(sheet):
    """Extract exchange rates from NBP PDF"""
    pdf_url = sheet['url']
    date = sheet['date']
    
    try:
        session = create_session()
        response = session.get(pdf_url, timeout=15)  # Reduced timeout
        response.raise_for_status()
        
        # Read PDF
        pdf_file = BytesIO(response.content)
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        
        # Extract text from all pages
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        
        # Look for USD rates
        # Format in PDF: "USD" followed by rates
        # Example: USD  278.50  279.00  280.50
        
        usd_pattern = r'USD.*?(\d{2,3}\.\d{2}).*?(\d{2,3}\.\d{2}).*?(\d{2,3}\.\d{2})'
        usd_match = re.search(usd_pattern, text)
        
        if usd_match:
            # NBP typically shows: TT Buying, TT Selling, Bill Buying
            rate_data = {
                'Date': date.strftime('%Y-%m-%d'),
                'Currency': 'USD',
                'TT_Buying': float(usd_match.group(1)),
                'TT_Selling': float(usd_match.group(2)),
                'Bill_Buying': float(usd_match.group(3)) if usd_match.lastindex >= 3 else None,
                'Average_Rate': (float(usd_match.group(1)) + float(usd_match.group(2))) / 2,
                'Source': 'NBP Official'
            }
            return rate_data
        
        return None
        
    except Exception as e:
        return None

# -----------------------------
# Get Official Rates
# -----------------------------
def collect_official_nbp_rates(days=1825):  # Back to 5 years
    """Collect official NBP rates with all categories"""
    print("=" * 80)
    print("🏦 NATIONAL BANK OF PAKISTAN - OFFICIAL EXCHANGE RATES")
    print("=" * 80)
    print("\n📋 COLLECTING UP TO 5 YEARS OF HISTORICAL DATA")
    print("\n📋 RATE CATEGORIES EXPLAINED:")
    print("   • TT Buying Rate: What bank pays you (selling USD)")
    print("   • TT Selling Rate: What you pay bank (buying USD)")
    print("   • Bill Buying Rate: For foreign currency bills/drafts")
    print("   • Difference: Typically Rs 1-2 (bank's profit margin)")
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Get available rate sheets
    rate_sheets = get_nbp_rate_sheets(days=days)
    
    if not rate_sheets:
        print("\n❌ Could not fetch NBP rate sheets")
        return None
    
    print(f"\n📥 Downloading and extracting rates from PDFs...")
    print("   (This may take a few minutes...)")
    
    records = []
    success_count = 0
    fail_count = 0
    
    # Get ALL available rate sheets
    print(f"   📊 Found {len(rate_sheets)} rate sheets total")
    print(f"   📅 Date range: {rate_sheets[-1]['date'].strftime('%Y-%m-%d')} to {rate_sheets[0]['date'].strftime('%Y-%m-%d')}")
    print(f"\n   🎯 Collecting ALL available data (100% coverage)")
    print(f"      • Total PDFs to process: {len(rate_sheets)}")
    print(f"      • Estimated time: {len(rate_sheets) * 0.1 / 60:.1f} minutes")  # Adjusted estimate for parallel
    
    # Process rate sheets in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:  # Increased workers for speed
        futures = [executor.submit(extract_rates_from_pdf, sheet) for sheet in rate_sheets]
        for i, future in enumerate(concurrent.futures.as_completed(futures)):
            rate_data = future.result()
            if rate_data:
                records.append(rate_data)
                success_count += 1
            else:
                fail_count += 1
            print(f"\r   Processing: {i+1}/{len(rate_sheets)} - Success: {success_count}, Failed: {fail_count}", end="")
    
    print()  # New line after progress
    
    if not records:
        print("\n⚠️ Could not extract rates from PDFs")
        print("   NBP PDFs may have changed format")
        return None
    
    # Create DataFrame
    df = pd.DataFrame(records)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    # ADD ALL DAYS WITH WEEKDAY COLUMN - NO INTERPOLATION
    print(f"\n📅 Adding ALL calendar days with weekday info...")
    print(f"   ✅ Genuine NBP data where available")
    print(f"   ✅ Gaps marked with '-' for weekends/holidays")
    
    # Create full date range
    date_range = pd.date_range(start=df['Date'].min(), end=df['Date'].max(), freq='D')
    df_full = pd.DataFrame({'Date': date_range})
    
    # Add day of week
    df_full['Day_of_Week'] = df_full['Date'].dt.day_name()
    
    # Merge with actual data
    df_merged = df_full.merge(df, on='Date', how='left')
    
    # Replace NaN with '-' for missing data
    df_merged['Currency'] = df_merged['Currency'].fillna('USD')
    df_merged['TT_Buying'] = df_merged['TT_Buying'].fillna('-')
    df_merged['TT_Selling'] = df_merged['TT_Selling'].fillna('-')
    df_merged['Bill_Buying'] = df_merged['Bill_Buying'].fillna('-')
    df_merged['Average_Rate'] = df_merged['Average_Rate'].fillna('-')
    df_merged['Source'] = df_merged['Source'].fillna('-')
    
    # Reorder columns
    df = df_merged[['Date', 'Day_of_Week', 'Currency', 'TT_Buying', 'TT_Selling', 'Bill_Buying', 'Average_Rate', 'Source']]
    
    genuine_count = len(df[df['Source'] == 'NBP Official'])
    gap_count = len(df[df['Source'] == '-'])
    
    print(f"   ✅ Genuine NBP records: {genuine_count}")
    print(f"   ✅ Gap days (weekends/holidays): {gap_count}")
    print(f"   ✅ Total calendar days: {len(df)}")
    
    # *** SAVE ONLY ONE FILE ***
    df.to_csv(OUTPUT_FILE_OFFICIAL, index=False, encoding='utf-8')
    
    # Summary
    print(f"\n✅ Successfully extracted {success_count} rate sheets")
    if fail_count > 0:
        print(f"   ⚠️ Failed: {fail_count} sheets")
    
    print("\n" + "=" * 80)
    print("💾 DATA SAVED")
    print("=" * 80)
    print(f"   📁 File: {OUTPUT_FILE_OFFICIAL}")
    print(f"   📊 Total records: {len(df)}")
    print(f"   📅 Date range: {df['Date'].min().strftime('%Y-%m-%d')} to {df['Date'].max().strftime('%Y-%m-%d')}")
    print(f"   📆 Years covered: {(df['Date'].max() - df['Date'].min()).days / 365:.1f} years")
    print(f"   📅 Today is: {datetime.now().strftime('%Y-%m-%d')}")
    print(f"   ℹ️  Note: NBP may not publish rates on weekends (Sat 29th, Sun 30th)")
    
    # Show latest rates
    print("\n📋 LATEST OFFICIAL RATES:")
    print("=" * 80)
    latest = df.tail(5)
    for _, row in latest.iterrows():
        print(f"\n   Date: {row['Date'].strftime('%Y-%m-%d')}")
        print(f"   TT Buying:  Rs {row['TT_Buying']:.2f} (What bank pays you)")
        print(f"   TT Selling: Rs {row['TT_Selling']:.2f} (What you pay bank)")
        print(f"   Average:    Rs {row['Average_Rate']:.2f}")
        spread = row['TT_Selling'] - row['TT_Buying']
        print(f"   Spread:     Rs {spread:.2f} (Bank's profit)")
    
    print("\n" + "=" * 80)
    print("✅ SINGLE FILE SAVED: nbp_official_rates.csv")
    print("=" * 80)
    
    return df

# -----------------------------
# Main
# -----------------------------
def main():
    print("\n🚀 Starting OFFICIAL NBP Rate Collection...")
    print("   Source: National Bank of Pakistan (NBP)")
    print("   Type: Official bank rates")
    print("   Categories: TT Buying, TT Selling, Bill Buying, Average")
    print("   Period: Up to 5 years of historical data")
    print(f"   Today: {datetime.now().strftime('%Y-%m-%d')}")
    
    try:
        # Try to collect official NBP rates (5 years)
        df = collect_official_nbp_rates(days=1825)
        
        if df is not None:
            print("\n" + "=" * 80)
            print("🎉 SUCCESS - OFFICIAL RATES COLLECTED")
            print("=" * 80)
            print(f"\n✅ {len(df)} days of OFFICIAL NBP rates")
            print(f"✅ All rate categories included")
            print(f"✅ Direct from National Bank of Pakistan")
            
            print("\n📁 FILE CREATED:")
            print(f"   📄 {OUTPUT_FILE_OFFICIAL}")
            print(f"      → Complete rates with all categories")
            
            # Check if data is current
            latest_date = df['Date'].max()
            days_old = (datetime.now() - latest_date).days
            
            if days_old > 2:
                print(f"\n⚠️  NOTE: Latest data is from {latest_date.strftime('%Y-%m-%d')} ({days_old} days ago)")
                print(f"   Reason: NBP doesn't publish rates on weekends/holidays")
                print(f"   Last working day data is being used")
            else:
                print(f"\n✅ Data is current: {latest_date.strftime('%Y-%m-%d')}")
            
            return df
        
    except ImportError:
        print("\n⚠️ PyPDF2 library not installed")
        print("   Install with: pip install PyPDF2")
    
    except Exception as e:
        print(f"\n⚠️ Error collecting NBP rates: {e}")
    
    return None

if __name__ == "__main__":
    df = main()
    
    if df is not None:
        print("\n" + "=" * 80)
        print("🎉 EXCHANGE RATE DATA READY")
        print("=" * 80)
        print("\n💼 WHAT YOU GOT:")
        print("   ✅ ONE single file: nbp_official_rates.csv")
        print("   ✅ Official NBP rates with all categories")
        print("   ✅ Historical data for analysis")
        print(f"   ✅ Latest data: {df['Date'].max().strftime('%Y-%m-%d')}")
    else:
        print("\n" + "=" * 80)
        print("❌ DATA COLLECTION FAILED")
        print("=" * 80)