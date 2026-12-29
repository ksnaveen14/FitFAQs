# deploy_assets.py
import streamlit as st
from huggingface_hub import hf_hub_download
from embed import INDEX_FILE, METADATA_FILE

REPO = "ksnaveen14/fitrag-index"

def ensure_index() -> None:
    """Download the prebuilt index if it is not on disk (deployed app)."""
    if INDEX_FILE.exists() and METADATA_FILE.exists():
        return  # local run: nothing to do
    INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
    for f in (INDEX_FILE, METADATA_FILE):
        hf_hub_download(
            repo_id=REPO, repo_type="dataset", filename=f.name,
            token=st.secrets["HF_TOKEN"], local_dir=str(f.parent),
        )