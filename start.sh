#!/bin/bash
# ================================================================================
# 🚀 POULTRY PREDICTOR - ONE-CLICK STARTUP (Linux/Mac)
# ================================================================================

echo "================================================================================"
echo "🚀 POULTRY PRICE PREDICTOR - STARTUP"
echo "================================================================================"
echo ""

cd "$(dirname "$0")"

echo "[1/3] Checking Python..."
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 not found! Please install Python 3.11+"
    exit 1
fi
echo "✅ Python found: $(python3 --version)"
echo ""

echo "[2/3] Installing dependencies..."
pip3 install -r requirements_production.txt --quiet
echo "✅ Dependencies ready"
echo ""

echo "[3/3] Starting services..."
echo ""

# Check if models exist
if [ ! -f production_models/production_models_*.joblib ]; then
    echo "⚠️  No models found. Training initial models..."
    python3 production_training.py
    if [ $? -ne 0 ]; then
        echo "❌ Training failed!"
        exit 1
    fi
    echo "✅ Models trained"
    echo ""
fi

echo "Starting API server..."
nohup python3 production_api.py > logs/api.log 2>&1 &
API_PID=$!
sleep 5

echo "Starting scheduler..."
nohup python3 automated_scheduler.py > logs/scheduler.log 2>&1 &
SCHEDULER_PID=$!
sleep 2

echo ""
echo "================================================================================"
echo "✅ SYSTEM STARTED!"
echo "================================================================================"
echo ""
echo "🌐 API: http://localhost:8000"
echo "📊 Docs: http://localhost:8000/docs"
echo "💓 Health: http://localhost:8000/health"
echo ""
echo "⏰ Scheduler: Running (daily at 02:00 AM)"
echo ""
echo "📝 Logs:"
echo "   API: tail -f logs/api.log"
echo "   Scheduler: tail -f logs/scheduler.log"
echo ""
echo "PIDs:"
echo "   API: $API_PID"
echo "   Scheduler: $SCHEDULER_PID"
echo ""
echo "Testing API..."
sleep 3
curl -s http://localhost:8000/health | python3 -m json.tool
echo ""
echo ""
echo "================================================================================"
echo "🎉 ALL SET! Your API is now live."
echo "================================================================================"
echo ""
echo "To stop:"
echo "  kill $API_PID $SCHEDULER_PID"
echo ""
