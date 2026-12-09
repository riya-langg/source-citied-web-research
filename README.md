# Module 5 — Source-Cited Web Research Agent

## Files
- `module5_research_agent.py` — complete Python implementation of Q1–Q5.
- `reflection.md` — 500–700 word assignment reflection.
- `artifacts/` — created when the agent is run; includes `brief.md`, `report.json`, `tool_logs.json`, and `scorecard.json`.

## Run in Google Colab
1. Upload `module5_research_agent.py` to Colab, or open it in a Python runtime.
2. Install dependencies:
   ```python
   !pip -q install "pydantic-ai-slim[openai]" ddgs requests beautifulsoup4 python-dotenv
   ```
3. Set your OpenRouter key securely:
   ```python
   import os
   from getpass import getpass
   os.environ["OPENROUTER_API_KEY"] = getpass("OpenRouter API key: ")
   ```
4. Run the script and enter your research topic:
   ```python
   %run module5_research_agent.py
   ```
5. Inspect all generated files in `artifacts/`. Verify the sources, claims, citations, and quotations manually before submission.
6. Do not share the notebook with the API key in its output or environment.

## Notes
- The script intentionally does not fabricate research outputs without a successful live run.
- A scorecard check can fail if the live sources do not provide three domains or two extractable short quotations. In that case, rerun with a more focused topic or inspect the retrieved sources and improve extraction.
- The script includes public-URL checks and request timeouts, but it is an educational prototype, not a hardened production crawler.
