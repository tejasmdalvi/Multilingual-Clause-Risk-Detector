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
import concurrent.futures
from openai import OpenAI

st.set_page_config(layout="wide", page_title="Legal Clause Risk Analyzer")


OPENROUTER_KEYS = [
   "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",
   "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",
   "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",
 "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"

]

BASE_URL = "https://openrouter.ai/api/v1"
clients = [OpenAI(base_url=BASE_URL, api_key=k) for k in OPENROUTER_KEYS]


# Random Forest + TF-IDF

try:
    rf_model = joblib.load("rf_word_char_tfidf_model.pkl")
    tfidf = joblib.load("word_char_tfidf_vectorizer.pkl")
except Exception as e:
    st.error(f" Error loading model/vectorizer: {e}")
    st.stop()

#tesseract OCR
try:
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
except Exception:
    st.warning(" Tesseract not found — OCR may not work if not installed or path not set.")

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
    st.warning(" Poppler not found — OCR for scanned PDFs may fail.")


# Clause Splitting

try:
    nlp = spacy.load("en_core_web_sm")
except Exception as e:
    st.error(f"Error loading spaCy: {e}")
    st.info("Run 'python -m spacy download en_core_web_sm' in terminal.")
    st.stop()


#Extract Text using PyPDF2 

def extract_text_from_file(uploaded_file):
    """
    Extract text from TXT, images, or PDFs.
    Uses PyPDF2 for all PDFs (fast + preserves normal spacing).
    Falls back to OCR only if text extraction fails.
    """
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

        # fallback to OCR only if no text extracted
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


# fallback

def template_reasoning(risk):
    templates = {
        "high": "This clause creates significant legal or financial exposure and may lead to disputes or liabilities.",
        "medium": "This clause carries moderate risk and could create potential compliance or operational challenges.",
        "low": "This clause presents minimal risk and can be managed through standard contractual measures.",
        "safe": "This clause poses no apparent risk and is standard in most legal agreements.",
    }
    return templates.get(risk.lower(), "No reasoning available.")

# ==================================================
# MODEL SELECTION
# ==================================================
def pick_model_for_risk(risk):
    r = risk.lower()
    if r == "high":
        return "arliai/qwq-32b-arliai-rpr-v1:free"
    if r == "medium":
        return "google/gemma-3-12b-it:free"
    return "google/gemma-3n-e4b-it:free"

# ==================================================
# WORKER: single clause -> one model call
# ==================================================
def process_clause(client, clause, risk, max_tokens=400):
    model_name = pick_model_for_risk(risk)
    prompt = f"""Provide a concise 2–3 sentence explanation why the clause below fits the {risk} risk level.
Focus exclusively on legal exposure, compliance risk, and likely consequences.
Do NOT include salutations, role descriptions, next steps, or any extra commentary — only the reasoning.
Clause: {clause}
"""
    try:
        start = time.time()
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=max_tokens,
        )
        reasoning = " ".join(response.choices[0].message.content.strip().split())
        elapsed = round(time.time() - start, 2)
        return {"clause": clause, "risk": risk, "reasoning": reasoning, "time": elapsed, "model": model_name}
    except Exception as e:
        err_text = str(e)
        if "429" in err_text or "rate limit" in err_text.lower():
            fallback_model = "google/gemma-3-12b-it:free"
            if model_name != fallback_model:
                try:
                    start = time.time()
                    response = client.chat.completions.create(
                        model=fallback_model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.0,
                        max_tokens=max_tokens,
                    )
                    reasoning = " ".join(response.choices[0].message.content.strip().split())
                    elapsed = round(time.time() - start, 2)
                    return {
                        "clause": clause,
                        "risk": risk,
                        "reasoning": reasoning + f" (fallback used: {fallback_model})",
                        "time": elapsed,
                        "model": fallback_model,
                    }
                except Exception as e2:
                    return {
                        "clause": clause,
                        "risk": risk,
                        "reasoning": template_reasoning(risk) + f"\n(Fallback failed: {e2})",
                        "error": str(e2),
                    }
        return {"clause": clause, "risk": risk, "reasoning": template_reasoning(risk), "error": err_text}

# analysis

def analyze_document(full_text):
    doc = nlp(full_text)
    clauses = [sent.text.strip() for sent in doc.sents if len(sent.text.strip()) > 15]
    if not clauses:
        st.error("No valid clauses found.")
        return []

    risks = [rf_model.predict(tfidf.transform([c]))[0] for c in clauses]
    st.info(f"Detected {len(clauses)} clauses — analyzing with {len(clients)} API keys...")

    results = []
    max_workers = min(32, len(clients) * 4)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_clause, clients[i % len(clients)], c, r)
                   for i, (c, r) in enumerate(zip(clauses, risks))]
        for f in concurrent.futures.as_completed(futures):
            try:
                results.append(f.result())
            except Exception as e:
                results.append({"clause": None, "risk": "safe",
                                "reasoning": template_reasoning("safe"), "error": str(e)})
    return results


#frontend

st.title("Civil Contract Analyser and Clause Risk Detector")

uploaded_file = st.file_uploader("📂 Upload your document", type=["txt", "pdf", "png", "jpg", "jpeg"])
if uploaded_file:
    with st.spinner("Extracting text... "):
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
                reasoning = item.get("reasoning", "")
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
                    st.markdown(f"**🧠 Reasoning:** {reasoning}")
                    if "error" in item:
                        st.caption(f"⚠️ Error / fallback used: {item['error']}")
            st.success("✅ Analysis complete!")
else:
    st.info("Please upload a document to begin.")
