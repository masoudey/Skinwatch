#!/usr/bin/env python3
"""Download open datasets into ml/data/raw/* folders."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.request import Request, urlopen, urlretrieve
import zipfile

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "ml" / "data" / "raw"


def run(cmd: list[str]) -> None:
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError("Command failed: " + " ".join(cmd))


def clone_repo(url: str, dest: Path) -> None:
    if dest.exists() and any(dest.iterdir()):
        print(f"[skip] {dest} already populated")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[git] {url} -> {dest}")
    run(["git", "clone", "--depth", "1", url, str(dest)])


def download_zip(url: str, dest_dir: Path, zip_name: str | None = None) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_name = zip_name or url.split("/")[-1]
    zip_path = dest_dir / zip_name
    if not zip_path.exists():
        print(f"[zip] {url} -> {zip_path}")
        urlretrieve(url, zip_path)
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dest_dir)
        zip_path.unlink(missing_ok=True)
    except zipfile.BadZipFile:
        print(f"[warn] Not a zip file: {zip_path}")


def _stream_to_file(resp, dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with dest_path.open("wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)


def download_gdrive_file(file_id: str, dest_path: Path) -> None:
    url = f"https://drive.google.com/uc?export=download&id={file_id}"
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req) as resp:
        content_disp = resp.headers.get("Content-Disposition", "")
        if "attachment" in content_disp:
            _stream_to_file(resp, dest_path)
            return
        html = resp.read().decode("utf-8", errors="ignore")
    match = re.search(r"confirm=([0-9A-Za-z_]+)", html)
    if not match:
        raise RuntimeError("Google Drive confirmation token not found")
    confirm = match.group(1)
    url = f"https://drive.google.com/uc?export=download&confirm={confirm}&id={file_id}"
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req) as resp:
        _stream_to_file(resp, dest_path)


def download_hf_dataset(dataset: str, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    api_url = f"https://huggingface.co/api/datasets/{dataset}"
    print(f"[hf] {dataset} -> {dest_dir}")
    with urlopen(api_url) as resp:
        info = json.load(resp)
    siblings = info.get("siblings", [])
    for item in siblings:
        filename = item.get("rfilename")
        if not filename or filename.endswith(".gitattributes"):
            continue
        out_path = dest_dir / filename
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists():
            continue
        file_url = f"https://huggingface.co/datasets/{dataset}/resolve/main/{filename}"
        print(f"  - {filename}")
        urlretrieve(file_url, out_path)


def download_medical_dialog_processed(dest_dir: Path) -> None:
    dest = dest_dir / "processed_en"
    dest.mkdir(parents=True, exist_ok=True)
    files = {
        "train": "1ria4E6IdTIPsikL4Glm3uy1tFKJKw0W8",
        "validation": "1KAZneuwdfEVQQM6euCX4pMDP-9DQpiB5",
        "test": "10izqL71kcgnteYsf87Vh6j_mZ8sZM2Rc",
    }
    for split, file_id in files.items():
        out_path = dest / f"{split}.json"
        if out_path.exists():
            continue
        print(f"[gdrive] medical_dialog {split} -> {out_path}")
        download_gdrive_file(file_id, out_path)
        if zipfile.is_zipfile(out_path):
            with zipfile.ZipFile(out_path, "r") as zf:
                zf.extractall(dest)
            out_path.unlink(missing_ok=True)


def write_manual_note(dest_dir: Path, title: str, url: str) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    note = dest_dir / "README.md"
    if note.exists():
        return
    note.write_text(
        f"# {title}\n\nThis dataset requires manual download.\nSource: {url}\n",
        encoding="utf-8",
    )


def safe(name: str, fn, *args) -> None:
    try:
        fn(*args)
    except Exception as exc:
        print(f"[fail] {name}: {exc}")
        FAILURES.append(name)


def main() -> None:
    # Intent datasets
    safe("medical_dialog_meta", download_hf_dataset, "medical_dialog", RAW / "text" / "nlu" / "intent" / "meddialog")
    safe("medical_dialog_processed", download_medical_dialog_processed, RAW / "text" / "nlu" / "intent" / "meddialog")
    safe("medquad", clone_repo, "https://github.com/abachaa/MedQuAD", RAW / "text" / "nlu" / "intent" / "medquad")
    safe("healthsearchqa", clone_repo, "https://github.com/xiongbetty/healthsearchqa", RAW / "text" / "nlu" / "intent" / "healthsearchqa")
    safe("clinc150", clone_repo, "https://github.com/clinc/oos-eval", RAW / "text" / "nlu" / "intent" / "clinc150")

    # NER datasets
    safe("medmentions", clone_repo, "https://github.com/chanzuckerberg/MedMentions", RAW / "text" / "ner" / "medmentions")
    safe(
        "ncbi_train",
        download_zip,
        "https://www.ncbi.nlm.nih.gov/CBBresearch/Dogan/DISEASE/NCBItrainset_corpus.zip",
        RAW / "text" / "ner" / "ncbi_disease",
    )
    safe(
        "ncbi_dev",
        download_zip,
        "https://www.ncbi.nlm.nih.gov/CBBresearch/Dogan/DISEASE/NCBIdevelopset_corpus.zip",
        RAW / "text" / "ner" / "ncbi_disease",
    )
    safe(
        "ncbi_test",
        download_zip,
        "https://www.ncbi.nlm.nih.gov/CBBresearch/Dogan/DISEASE/NCBItestset_corpus.zip",
        RAW / "text" / "ner" / "ncbi_disease",
    )
    write_manual_note(
        RAW / "text" / "ner" / "bc5cdr",
        "BC5CDR",
        "https://biocreative.bioinformatics.udel.edu/resources/corpora/biocreative-v-cdr-corpus/",
    )
    write_manual_note(
        RAW / "text" / "ner" / "cadec",
        "CADEC",
        "https://data.csiro.au/collection/csiro:10948v1",
    )

    # Triage guideline sources (open)
    print("[note] Triage guidelines are web sources (NICE/DERMNET/AAD). Keep in knowledge/sources if needed.")

    # LLM SFT datasets
    safe("medquad_llm", clone_repo, "https://github.com/abachaa/MedQuAD", RAW / "text" / "llm" / "medquad")
    safe("pubmedqa_llm", clone_repo, "https://github.com/pubmedqa/pubmedqa", RAW / "text" / "llm" / "pubmedqa")
    safe("medmcqa", clone_repo, "https://github.com/MedMCQA/MedMCQA", RAW / "text" / "llm" / "medmcqa")
    safe("medqa", clone_repo, "https://github.com/jind11/MedQA", RAW / "text" / "llm" / "medqa")
    safe("pmc_patients", clone_repo, "https://github.com/pmc-patients/pmc-patients", RAW / "text" / "llm" / "pmc_patients")

    # RAG retrieval / reranker
    safe("scifact", clone_repo, "https://github.com/allenai/scifact", RAW / "text" / "rag" / "scifact")
    safe(
        "beir_trec_covid",
        download_zip,
        "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/trec-covid.zip",
        RAW / "text" / "rag" / "beir",
    )
    safe("pubmedqa_rag", clone_repo, "https://github.com/pubmedqa/pubmedqa", RAW / "text" / "rag" / "pubmedqa")

    if FAILURES:
        print("\nIncomplete downloads:")
        for name in FAILURES:
            print(f"- {name}")
        sys.exit(1)

    print("\nDone. All open datasets downloaded (manual notes added where required).")


if __name__ == "__main__":
    FAILURES: list[str] = []
    main()
