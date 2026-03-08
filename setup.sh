#!/usr/bin/env bash
# ──────────────────────────────────────────────
# DocMind Setup Script
# ──────────────────────────────────────────────
set -e

echo ""
echo "🧠  DocMind — RAG Document Q&A Chatbot"
echo "────────────────────────────────────────"

# Python check
python3 --version 2>/dev/null || { echo "❌  Python 3 not found"; exit 1; }

# Virtual env
if [ ! -d "venv" ]; then
    echo "📦  Creating virtual environment…"
    python3 -m venv venv
fi

source venv/bin/activate

echo "📥  Installing dependencies (this takes ~2 min first run)…"
pip install --upgrade pip -q
pip install -r requirements.txt -q

echo ""
echo "✅  Setup complete!"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🚀  Run the app:"
echo "    source venv/bin/activate"
echo "    streamlit run app.py"
echo ""
echo "🤖  For full LLM answers (optional):"
echo "    # Install Ollama: https://ollama.ai"
echo "    ollama pull llama3.2"
echo "    # Then enable 'Use Ollama' toggle in the UI"
echo ""
echo "💡  Without Ollama the app works in"
echo "    retrieval-only mode (shows best matching chunks)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
