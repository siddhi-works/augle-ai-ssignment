# Hugging Face Spaces (planned host)

The full app (`demo.py` + `demo.html`) includes live camera detection, which
needs a long-running server with more memory than Streamlit Community Cloud
offers. The intended host is a Docker Space on Hugging Face (free CPU tier).

Build from the repository root:

```
docker build -f deploy/huggingface/Dockerfile -t site-safety-check .
docker run -p 7860:7860 -e GEMINI_API_KEY=... site-safety-check
```

On a Space, add `GEMINI_API_KEY` as a secret. Questions are limited to 30 per
hour so a public link cannot exhaust the key. This Dockerfile has not been
built yet.
