"""remove_chatgpt_from_faiss.py
--------------------------------
Utility to find any FAISS-stored documents that mention "ChatGPT"
and rebuild the index without those documents.

Usage:
  python remove_chatgpt_from_faiss.py

This will create a timestamped backup of the existing FAISS index
directory and overwrite it with a new index excluding documents that
contain the substring "ChatGPT" (case-insensitive).
"""
from __future__ import annotations

import os
import shutil
import time
from typing import List

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

from config import get_embeddings, get_settings


def main() -> None:
    settings = get_settings()
    path = settings.faiss_index_dir
    embeddings = get_embeddings()

    if not os.path.isdir(path) or not os.path.exists(os.path.join(path, "index.faiss")):
        print(f"No FAISS index found at {path}")
        return

    print("Loading existing FAISS index (this may take a moment)...")
    store = FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)

    # Try to extract stored documents from the docstore
    docs: List[Document] = []
    offenders: List[Document] = []

    doc_items = []
    if hasattr(store, "docstore") and hasattr(store.docstore, "_dict"):
        doc_items = list(store.docstore._dict.items())
    elif hasattr(store, "_docstore") and hasattr(store._docstore, "_dict"):
        doc_items = list(store._docstore._dict.items())
    else:
        print("Could not find the internal docstore in the FAISS wrapper.\n")

    for _id, doc in doc_items:
        text = getattr(doc, "page_content", "") or ""
        if "chatgpt" in text.lower():
            offenders.append(doc)
        else:
            docs.append(doc)

    print(f"Found {len(offenders)} offending document(s) mentioning 'ChatGPT'.")

    if not offenders:
        print("No action required.")
        return

    # Backup existing index directory
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    backup_path = f"{path}.bak.{timestamp}"
    print(f"Backing up current index to {backup_path}...")
    shutil.copytree(path, backup_path)

    # Rebuild index from filtered docs
    print("Rebuilding FAISS index without offending documents...")
    new_store = FAISS.from_documents(docs, embeddings)
    # Ensure index directory exists
    os.makedirs(path, exist_ok=True)
    new_store.save_local(path)

    print("Rebuild complete. Offending documents removed and original backed up.")


if __name__ == "__main__":
    main()
