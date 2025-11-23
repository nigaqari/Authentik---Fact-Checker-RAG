import os
import streamlit as st
from groq import Groq
from transformers import pipeline
import torch
import json
import time
import re
import requests
import plotly.express as px

# --------------------------------------
# Streamlit Cloud: Load secrets
# --------------------------------------
GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
SERPER_KEY = st.secrets.get("SERPER_KEY", "")
HF_TOKEN = st.secrets.get("HF_TOKEN", "")

# --------------------------------------
# Page Config
# --------------------------------------
st.set_page_config(page_title="Authentik – AI Fact Checker", page_icon="🔍")

# --------------------------------------
# Groq client
# --------------------------------------
client = Groq(api_key=GROQ_API_KEY)

# --------------------------------------
# Load Hugging Face Model
# --------------------------------------
@st.cache_resource
def load_hf_model():
    device = 0 if torch.cuda.is_available() else -1
    model_name = "jy46604790/Fake-News-Bert-Detect"
    return pipeline("text-classification", model=model_name, device=device)

detector = load_hf_model()

# --------------------------------------
# Groq Models List
# --------------------------------------
MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "qwen/qwen3-32b"
]

# --------------------------------------
# Serper Search (RAG)
# --------------------------------------
def serper_search(query, count=3):
    if not SERPER_KEY:
        return []
    url = "https://google.serper.dev/search"
    headers = {"X-API-KEY": SERPER_KEY, "Content-Type": "application/json"}
    payload = {"q": query, "num": count}

    try:
        response = requests.post(url, json=payload, headers=headers)
        data = response.json()
        return [item.get("snippet", "") for item in data.get("organic", [])]
    except:
        return []

# --------------------------------------
# Ask Groq Model
# --------------------------------------
def ask_model(model, claim, sources):
    context = "\n\n".join([f"{i+1}. {s}" for i, s in enumerate(sources)])

    prompt = f"""
You are an expert fact-checker. Based on the following sources, verify the claim.

Claim: "{claim}"

Sources:
{context}

Respond ONLY in JSON like this:
{{"verdict":"REAL/FAKE/MISLEADING/UNKNOWN","confidence":0.0-1.0,"reason":"short explanation"}}
"""

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=400
        )
        text = response.choices[0].message.content.strip()
        match = re.search(r"\{.*\}", text, re.DOTALL)

        if match:
            return json.loads(match.group())
        else:
            return {"verdict": "UNKNOWN", "confidence": 0, "reason": "Invalid JSON"}

    except Exception as e:
        return {"verdict": "UNKNOWN", "confidence": 0, "reason": str(e)}

# --------------------------------------
# Majority Voting
# --------------------------------------
def verify_news_groq(claim):
    sources = serper_search(claim)
    results = []

    for model in MODELS:
        time.sleep(0.2)
        r = ask_model(model, claim, sources)
        r["model"] = model
        results.append(r)

    vote_counts = {}
    for r in results:
        v = r["verdict"]
        vote_counts[v] = vote_counts.get(v, 0) + 1

    final_verdict = max(vote_counts, key=vote_counts.get)
    avg_conf = sum(r["confidence"] for r in results) / len(results)

    return {
        "final_verdict": final_verdict,
        "avg_confidence": avg_conf,
        "sources": sources,
        "model_votes": results,
        "vote_count": vote_counts
    }

# --------------------------------------
# UI
# --------------------------------------
st.title("🔍 Authentik — AI Fact Checker (RAG + Groq)")
st.write("Paste any claim, headline, or WhatsApp forward below.")

text = st.text_area("Enter news/claim here:", height=200)

if st.button("Verify"):
    if not text.strip():
        st.error("Please enter a claim.")
        st.stop()

    with st.spinner("Analyzing..."):
        # HF quick classifier
        try:
            res = detector(text[:512])[0]
            label = res["label"]
            score = res["score"]
            hf_fake_score = score if label.upper() == "FAKE" else 1 - score
        except:
            hf_fake_score = 0.5

        # Groq majority voting
        groq_res = verify_news_groq(text)

        final = groq_res["final_verdict"]
        conf = groq_res["avg_confidence"]

        # Combined credibility score
        is_fake = final.upper() in ["FAKE", "MISLEADING", "UNKNOWN"]
        fake_weight = conf if is_fake else 1 - conf

        credibility = int((1 - (hf_fake_score * 0.4 + fake_weight * 0.6)) * 100)
        credibility = max(0, min(100, credibility))

    st.subheader("Result")

    if credibility >= 70:
        st.success(f"Credibility: {credibility}% — Likely REAL")
    elif credibility >= 40:
        st.warning(f"Credibility: {credibility}% — Unclear")
    else:
        st.error(f"Credibility: {credibility}% — Likely FAKE/Misleading")

    # Groq votes
    st.subheader("Model Votes")
    for vote in groq_res["model_votes"]:
        with st.expander(f"{vote['model']} — {vote['verdict']} ({vote['confidence']:.2f})"):
            st.write(vote["reason"])

    # RAG Sources
    st.subheader("Sources Retrieved")
    for i, s in enumerate(groq_res["sources"], 1):
        st.write(f"{i}. {s}")

    # Chart
    st.subheader("Model Agreement Chart")
    data = groq_res["vote_count"]
    fig = px.bar(
        x=list(data.keys()),
        y=list(data.values()),
        title="Model Agreement",
        labels={"x": "Verdict", "y": "Votes"}
    )
    st.plotly_chart(fig, use_container_width=True)
