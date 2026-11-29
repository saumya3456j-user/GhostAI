# Ghost AI

Modular desktop AI assistant backend with automatic online/offline provider failover (`Groq` -> `Google Gemini` -> `Ollama`).

## Setup & Verification

1. Activate the Python 3.12 virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Copy `.env.example` to `.env` and add your local keys:
   ```powershell
   Copy-Item .env.example .env
   ```
3. Verify tests and imports:
   ```powershell
   pytest
   python -m ghost_ai.main --check
   ```
