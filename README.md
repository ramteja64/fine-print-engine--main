# Fine Print Engine (Streamlit)

One app with three tabs: Compare, RAG agent (Gemini, runs inside the app), ML pipeline (TF-IDF + Logistic regression + MLP).
No n8n needed.

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Publish (Streamlit Community Cloud, free)
1. Put this folder in a GitHub repo (app.py at the top level).
2. share.streamlit.io -> New app -> pick the repo, branch main, main file app.py -> Deploy.
3. Optional shared key: app Settings -> Secrets -> add  GEMINI_API_KEY = "your key".
   Without it each user pastes their own free key (aistudio.google.com/apikey).

Contracts are sent to Google's Gemini API. Free-tier data may be used by Google to improve models. Do not upload confidential contracts.
