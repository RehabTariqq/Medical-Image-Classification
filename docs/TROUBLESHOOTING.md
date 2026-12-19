# Troubleshooting

- **`requirements.txt` not found:** you are one folder too high. Move into the inner project folder.
- **pip downloads fail or time out:** rerun `pip install --default-timeout 120 --retries 10 -r requirements.txt`. Pip resumes from its cache.
- **`WinError 32` during install:** close other programs and retry, or pause antivirus briefly.
- **"No trained model found":** run `python -m src.train`.
- **Push rejected (`fetch first`):** the remote has commits you lack. Pull and merge, never force-push.
- **Streamlit says the main file does not exist:** use the Paste GitHub URL option, and check that Streamlit has access to the repository.