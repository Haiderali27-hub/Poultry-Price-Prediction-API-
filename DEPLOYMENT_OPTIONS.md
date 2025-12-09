# Deployment Configuration for Free Servers
# Choose ONE option below based on your preference

## ============================================================
## OPTION 1: RENDER.COM (Recommended - Easy & Reliable)
## ============================================================
## Free tier: 750 hours/month, Auto-deploy from GitHub
## 
## Steps:
## 1. Push code to GitHub
## 2. Connect Render to your repo
## 3. Set build command: pip install -r requirements.txt
## 4. Set start command: python production_api.py
## 5. Auto-deploys on every git push
##
## Update workflow (2× weekly):
## - Run: update_and_deploy.bat
## - Render auto-deploys in 2-3 minutes
##
## Pros: ✅ Auto GitHub deploy, ✅ Reliable, ✅ Free SSL
## Cons: ❌ Sleeps after 15 min inactivity (use cron-job.org to ping)


## ============================================================
## OPTION 2: RAILWAY.APP (Good Alternative)
## ============================================================
## Free tier: $5 credit/month (≈500 hours)
##
## Similar to Render:
## - GitHub auto-deploy
## - May need to add web: python production_api.py to Procfile
##
## Pros: ✅ Fast deploys, ✅ Nice dashboard
## Cons: ❌ Credit expires monthly


## ============================================================
## OPTION 3: PYTHONANYWHERE (If you prefer SSH access)
## ============================================================
## Free tier: 1 web app, scheduled tasks at specific times
##
## Manual setup:
## 1. Upload code via Files tab
## 2. Install packages in Bash console
## 3. Configure WSGI for FastAPI
## 4. Use Tasks tab for scheduled scraping (Hacker plan - $5/mo)
##
## Pros: ✅ SSH/FTP access, ✅ Can run tasks
## Cons: ❌ More manual setup, ❌ Tasks need paid plan


## ============================================================
## RECOMMENDED WORKFLOW (All Options)
## ============================================================
## 
## Monday & Thursday mornings:
## 1. Double-click: update_and_deploy.bat
## 2. Wait 5 minutes
## 3. Server auto-updates
##
## That's it! No need to keep your PC on 24/7


## ============================================================
## KEEP SERVER AWAKE (Prevent sleeping)
## ============================================================
##
## Free services sleep after inactivity. Use cron-job.org:
##
## 1. Go to: https://cron-job.org
## 2. Create job: Ping https://your-app.onrender.com/health
## 3. Schedule: Every 10 minutes
## 4. Your API stays awake!


## ============================================================
## MOBILE APP INTEGRATION
## ============================================================
##
## Update your mobile app API URL to:
## - Render: https://your-app.onrender.com
## - Railway: https://your-app.up.railway.app
## - PythonAnywhere: https://yourusername.pythonanywhere.com
##
## Endpoints work the same:
## - POST /predict
## - GET /latest/{city}
## - GET /health
