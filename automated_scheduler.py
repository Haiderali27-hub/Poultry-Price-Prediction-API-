"""
================================================================================
⏰ AUTOMATED SCHEDULER
================================================================================
Runs daily scraping + retraining + API restart
================================================================================
"""

import schedule
import time
import subprocess
import os
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = "scheduler.log"

def log(message):
    """Log with timestamp"""
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    msg = f"[{timestamp}] {message}"
    print(msg)
    with open(LOG_FILE, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')

def run_scraper():
    """Run data scraper"""
    log("🔄 Running data scraper...")
    try:
        result = subprocess.run(
            ['python', 'automated_scraper.py'],
            cwd=SCRIPT_DIR,
            capture_output=True,
            text=True,
            timeout=600  # 10 minutes timeout
        )
        
        if result.returncode == 0:
            log("✅ Scraper completed successfully")
            return True
        else:
            log(f"❌ Scraper failed: {result.stderr}")
            return False
            
    except Exception as e:
        log(f"❌ Error running scraper: {e}")
        return False

def run_training():
    """Run model training"""
    log("🤖 Running model training...")
    try:
        result = subprocess.run(
            ['python', 'production_training.py'],
            cwd=SCRIPT_DIR,
            capture_output=True,
            text=True,
            timeout=3600  # 1 hour timeout
        )
        
        if result.returncode == 0:
            log("✅ Training completed successfully")
            return True
        else:
            log(f"❌ Training failed: {result.stderr}")
            return False
            
    except Exception as e:
        log(f"❌ Error running training: {e}")
        return False

def restart_api():
    """Restart API server to load new models"""
    log("🌐 Restarting API server...")
    try:
        # Kill existing API process
        if os.name == 'nt':  # Windows
            subprocess.run(['taskkill', '/F', '/IM', 'python.exe', '/FI', 'WINDOWTITLE eq FastAPI*'], 
                          capture_output=True)
        else:  # Linux
            subprocess.run(['pkill', '-f', 'production_api.py'], capture_output=True)
        
        time.sleep(5)
        
        # Start new API process in background
        if os.name == 'nt':
            subprocess.Popen(
                ['python', 'production_api.py'],
                cwd=SCRIPT_DIR,
                creationflags=subprocess.CREATE_NEW_CONSOLE
            )
        else:
            subprocess.Popen(
                ['nohup', 'python', 'production_api.py', '&'],
                cwd=SCRIPT_DIR
            )
        
        log("✅ API server restarted")
        return True
        
    except Exception as e:
        log(f"⚠️  Error restarting API: {e}")
        return False

def daily_workflow():
    """Complete daily workflow"""
    log("="*70)
    log("🚀 STARTING DAILY AUTOMATED WORKFLOW")
    log("="*70)
    
    # Step 1: Scrape data
    scrape_success = run_scraper()
    
    # Step 2: Retrain models (even if scraping partially failed)
    if scrape_success:
        training_success = run_training()
        
        # Step 3: Restart API if training succeeded
        if training_success:
            restart_api()
    else:
        log("⚠️  Skipping training due to scraping failure")
    
    log("="*70)
    log("✅ DAILY WORKFLOW COMPLETED")
    log("="*70 + "\n")

def main():
    """Main scheduler"""
    log("="*70)
    log("⏰ AUTOMATED SCHEDULER STARTED")
    log("="*70)
    log(f"📅 Scheduled daily run at 02:00 AM")
    log(f"🔄 Manual trigger available with CTRL+C -> run_now")
    log("="*70 + "\n")
    
    # Schedule daily at 2 AM
    schedule.every().day.at("02:00").do(daily_workflow)
    
    # Optional: Run immediately on startup
    # daily_workflow()
    
    print("\n✅ Scheduler is running...")
    print("   📅 Daily execution: 02:00 AM")
    print("   🛑 Press CTRL+C to stop\n")
    
    while True:
        schedule.run_pending()
        time.sleep(60)  # Check every minute

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("\n⏸️  Scheduler stopped by user")
    except Exception as e:
        log(f"\n❌ Scheduler error: {e}")
