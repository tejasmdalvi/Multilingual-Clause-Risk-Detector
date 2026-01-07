# ==================================================
# ⚖️ Legal Document Risk Analyzer (Random Forest ONLY)
# ==================================================

import streamlit as st
import os
import spacy
import joblib
from PyPDF2 import PdfReader
from pdf2image import convert_from_path
import pytesseract
from PIL import Image
import tempfile
import time

# ==================================================
# PAGE CONFIGURATION
# ==================================================
st.set_page_config(layout="wide", page_title="Legal Clause Risk Analyzer")

# ==================================================
# STEP 1 — Load Random Forest + TF-IDF
# ==================================================
try:
    rf_model = joblib.load("rf_word_char_tfidf_model.pkl")
    tfidf = joblib.load("word_char_tfidf_vectorizer.pkl")
except Exception as e:
    st.error(f"⚠️ Error loading model/vectorizer: {e}")
    st.stop()

# ==================================================
# STEP 2 — Setup OCR Tools
# ==================================================
try:
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
except Exception:
    st.warning("⚠️ Tesseract not found — OCR may not work if not installed or path not set.")

POPPLER_PATH = None
for path in [
    r"C:\Users\DTS-07\Downloads\poppler-25.07.0\Library\bin",
    r"C:\poppler-25.07.0\bin",
    "/usr/bin",
    "/usr/local/bin",
]:
    if os.path.exists(path) and (
        os.path.isfile(os.path.join(path, "pdfinfo")) or os.path.isfile(os.path.join(path, "pdfinfo.exe"))
    ):
        POPPLER_PATH = path
        break
if not POPPLER_PATH:
    st.warning("⚠️ Poppler not found — OCR for scanned PDFs may fail.")

# ==================================================
# STEP 3 — Load spaCy for Clause Splitting
# ==================================================
try:
    nlp = spacy.load("en_core_web_sm")
except Exception as e:
    st.error(f"Error loading spaCy: {e}")
    st.info("Run 'python -m spacy download en_core_web_sm' in terminal.")
    st.stop()

# ==================================================
# STEP 4 — Helper: Extract Text
# ==================================================
def extract_text_from_file(uploaded_file):
    ext = uploaded_file.name.split(".")[-1].lower()

    if ext == "txt":
        try:
            return uploaded_file.read().decode("utf-8")
        except Exception as e:
            st.error(f"Failed to read txt file: {e}")
            return None

    elif ext == "pdf":
        text = ""
        try:
            reader = PdfReader(uploaded_file)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        except Exception:
            text = ""

        if not text.strip():
            st.info("No text detected — using OCR fallback.")
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getbuffer())
                tmp_path = tmp.name
            try:
                images = convert_from_path(tmp_path, poppler_path=POPPLER_PATH)
                for img in images:
                    text += pytesseract.image_to_string(img) + "\n"
            finally:
                os.remove(tmp_path)
        return text

    elif ext in ["png", "jpg", "jpeg"]:
        try:
            img = Image.open(uploaded_file)
            return pytesseract.image_to_string(img)
        except Exception as e:
            st.error(f"OCR on image failed: {e}")
            return None

    st.error(f"Unsupported file format: {ext}")
    return None

# ==================================================
# MAIN ANALYSIS — Random Forest ONLY
# ==================================================
def analyze_document(full_text):
    doc = nlp(full_text)
    clauses = [sent.text.strip() for sent in doc.sents if len(sent.text.strip()) > 15]

    if not clauses:
        st.error("No valid clauses found.")
        return []

    risks = [rf_model.predict(tfidf.transform([c]))[0] for c in clauses]

    results = [{"clause": c, "risk": r} for c, r in zip(clauses, risks)]
    return results

# ==================================================
# STREAMLIT UI
# ==================================================
st.title("Civil Contract Analyzer — Clause Risk Detector (RF Model Only)")

uploaded_file = st.file_uploader("📂 Upload your document", type=["txt", "pdf", "png", "jpg", "jpeg"])
if uploaded_file:
    with st.spinner("Extracting text..."):
        text = extract_text_from_file(uploaded_file)

    if not text or len(text.strip()) < 20:
        st.error("⚠️ Not enough text extracted.")
    else:
        st.subheader("📄 Document Preview (first 2000 characters)")
        st.text_area("Preview", text[:2000], height=200, disabled=True)

        if st.button("🔍 Analyze Document", type="primary"):
            start_total = time.time()
            with st.spinner("Analyzing clauses..."):
                results = analyze_document(text)
            total_elapsed = round(time.time() - start_total, 2)

            st.subheader("📊 Clause-by-Clause Risk Analysis")
            for item in results:
                clause = item.get("clause", "")
                risk = (item.get("risk", "") or "").lower()

                with st.container():
                    if risk == "high":
                        st.error("🔴 **High Risk Clause**")
                    elif risk == "medium":
                        st.warning("🟡 **Medium Risk Clause**")
                    elif risk == "low":
                        st.info("🔵 **Low Risk Clause**")
                    else:
                        st.success("🟢 **Safe Clause**")
                    st.markdown(f"**Clause:** {clause}")

            st.success(f"✅ Analysis complete in {total_elapsed} seconds!")
else:
    st.info("Please upload a document to begin.")
