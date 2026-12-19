# Deployment

The app runs on Streamlit Community Cloud: https://medicalimages.streamlit.app/

1. Push the repository to GitHub, including `models/cnn.pt` and `reports/`.
2. On share.streamlit.io, choose the repository, branch `main` and main file `app/streamlit_app.py`.
3. Deploy. Dependencies install from `requirements.txt`.

The app does not download the dataset at runtime. It only needs the committed model and reports.