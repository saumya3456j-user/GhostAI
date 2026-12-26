# Ghost AI

Modular, offline-first desktop AI assistant backend with automatic online/offline provider failover (`Groq` -> `Google Gemini` -> `Ollama`), an `AgentEngine` with safe tools, Playwright/Windows automation, and **MongoDB Community Server** persistence via PyMongo's native `AsyncMongoClient`.

## 1. MongoDB Community Server Setup (Windows)

1. Download and install **MongoDB Community Server** (with the Windows Service enabled) from the official MongoDB Download Center.
2. Start or stop the Windows service from an elevated PowerShell prompt:
   ```powershell
   # Check status
   Get-Service -Name MongoDB

   # Start MongoDB
   Start-Service -Name MongoDB

   # Stop MongoDB
   Stop-Service -Name MongoDB
   ```
   *(Default local endpoint: `mongodb://localhost:27017`)*

## 2. Environment Configuration

1. Activate the Python 3.12 virtual environment:
   ```powershell
   cd D:\GhostAi
   .\.venv\Scripts\Activate.ps1
   ```
2. Copy `.env.example` to `.env` (never commit `.env`) and configure keys & MongoDB settings:
   ```powershell
   Copy-Item .env.example .env
   ```
   Key database variables in `.env`:
   ```dotenv
   MONGODB_URI=mongodb://localhost:27017
   MONGODB_DATABASE=ghost_ai
   MONGODB_CONNECT_TIMEOUT_MS=5000
   GHOST_SQLITE_PATH=./data/ghost_ai.db
   ```

## 3. Migrating Existing SQLite Data to MongoDB

If you have an existing SQLite database (for example `./data/ghost_ai.db`), migrate it idempotently to MongoDB without deleting or modifying the SQLite file:

```powershell
# Optional: specify --sqlite-path if different from GHOST_SQLITE_PATH
python -m ghost_ai.db.migration --sqlite-path .\data\ghost_ai.db
```

The migration script opens SQLite read-only, preserves IDs and UTC timestamps, skips existing records on reruns, verifies counts and key fields, and prints a JSON summary.

## 4. Backup and Rollback Instructions

- **Before migrating or upgrading:** Back up your SQLite file and/or export MongoDB collections:
  ```powershell
  Copy-Item .\data\ghost_ai.db .\data\ghost_ai.db.bak
  # If MongoDB Database Tools (mongodump) are installed:
  mongodump --uri="mongodb://localhost:27017" --db=ghost_ai --out=.\data\mongo_backup
  ```
- **Rollback:** The migration never deletes or modifies the original SQLite file. To roll back after migration, stop Ghost AI, restore your SQLite backup (`.\data\ghost_ai.db.bak`), or clear the migrated MongoDB database (`db.dropDatabase()` in `mongosh`) before rerunning.

## 5. Starting Ghost AI & Running Tests

```powershell
# Validate configuration
python -m ghost_ai.main --check

# Start local-only FastAPI backend on http://127.0.0.1:8765
python -m ghost_ai.main

# Run linter and full test suite
ruff check src tests
pytest -v
```
