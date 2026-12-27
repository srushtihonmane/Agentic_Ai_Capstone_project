"""The user's own resume upload and application-form details.

Both live in storage/ (gitignored), so personal data never lands in the repo.
"""
import io
import json

from src.config import STORAGE_DIR, USER_RESUME_PATH

PROFILE_PATH = STORAGE_DIR / "profile.json"

# key -> label; the fields nearly every application form asks for
FIELDS = {
    "name": "Full name", "email": "Email", "phone": "Phone", "location": "Current location",
    "linkedin": "LinkedIn URL", "github": "GitHub URL", "portfolio": "Portfolio URL",
    "education": "Degree, college, graduation year", "notice": "Availability / notice period",
    "work_auth": "Work authorisation",
}


def load_profile() -> dict:
    try:
        data = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        data = {}
    return {k: str(data.get(k) or "") for k in FIELDS}


def save_profile(values: dict) -> None:
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    clean = {k: str(values.get(k) or "").strip() for k in FIELDS}
    PROFILE_PATH.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")


def save_resume(filename: str, data: bytes) -> int:
    """Store an uploaded .md/.txt/.pdf resume as text. Returns its length in characters."""
    if filename.lower().endswith(".pdf"):
        from pypdf import PdfReader

        text = "\n\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)
    else:
        text = data.decode("utf-8", errors="replace")
    text = text.strip()
    if len(text) < 100:
        raise ValueError("Hardly any text found. If this is a scanned PDF, upload a text version instead.")
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    USER_RESUME_PATH.write_text(text, encoding="utf-8")
    return len(text)
