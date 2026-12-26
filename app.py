import asyncio
import io
import os
import tempfile

import chromadb
import edge_tts
import pandas as pd
import speech_recognition as sr
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

# 1. Config & Gemini Client
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    st.error("GEMINI_API_KEY nahi mili. Local ke liye .env aur Streamlit Cloud ke liye Secrets mein set karein.")
    st.stop()

client = genai.Client(api_key=GEMINI_API_KEY)

INVENTORY_FILE = "inventory.csv"
POLICY_FILE = "policies.txt"
MODEL_NAME = "gemini-3.5-flash-lite"


# 2. RAG Setup (ChromaDB)
@st.cache_resource
def setup_rag():
    chroma_client = chromadb.Client()
    collection = chroma_client.get_or_create_collection(name="vyapaar_policies")

    if collection.count() == 0 and os.path.exists(POLICY_FILE):
        with open(POLICY_FILE, "r", encoding="utf-8") as f:
            text = f.read()
        chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]
        if chunks:
            ids = [f"chunk_{i}" for i in range(len(chunks))]
            collection.add(documents=chunks, ids=ids)
    return collection


policy_collection = setup_rag()


# 3. Agentic AI Tools (Python Functions)
def search_policy(query: str) -> str:
    """GST rules, return policies, ya vendor details dhoondhne ke liye RAG tool."""
    results = policy_collection.query(query_texts=[query], n_results=2)
    docs = results.get("documents", [[]])[0]
    return "\n".join(docs) if docs else "Koi relevant policy nahi mili."


def update_stock(item_name: str, change_qty: int) -> str:
    """Dukaan ke inventory mein kisi item ka stock add (+) ya minus (-) karne ke liye tool."""
    if not os.path.exists(INVENTORY_FILE):
        return f"{INVENTORY_FILE} file nahi mili."

    df = pd.read_csv(INVENTORY_FILE)
    mask = df["item"].astype(str).str.lower() == item_name.strip().lower()
    if mask.any():
        current_qty = int(df.loc[mask, "quantity"].values[0])
        new_qty = max(0, current_qty + int(change_qty))
        df.loc[mask, "quantity"] = new_qty
        df.to_csv(INVENTORY_FILE, index=False)
        return f"{item_name} ka stock update ho gaya. Nayi quantity: {new_qty}."
    return f"Item '{item_name}' inventory mein nahi mila."


def check_low_stock() -> str:
    """Un sabhi items ki list nikalne ke liye jinka stock kam (low) hai."""
    if not os.path.exists(INVENTORY_FILE):
        return f"{INVENTORY_FILE} file nahi mili."

    df = pd.read_csv(INVENTORY_FILE)
    low = df[df["quantity"] <= df["min_stock"]]
    if low.empty:
        return "Sabhi items ka stock sufficient hai."
    items = [f"{row['item']} ({row['quantity']} bache hain, min {row['min_stock']})" for _, row in low.iterrows()]
    return "Low stock items: " + ", ".join(items)


def generate_bill(item_name: str, quantity: int) -> str:
    """Customer ke liye bill calculate karne aur total amount batane ke liye tool."""
    if not os.path.exists(INVENTORY_FILE):
        return f"{INVENTORY_FILE} file nahi mili."

    df = pd.read_csv(INVENTORY_FILE)
    mask = df["item"].astype(str).str.lower() == item_name.strip().lower()
    if mask.any():
        price = float(df.loc[mask, "price"].values[0])
        total = price * int(quantity)
        return f"Bill ready: {int(quantity)} x {item_name} (@ ₹{price}) = Total ₹{total}."
    return f"Item '{item_name}' inventory mein nahi mila."


# 4. Voice Functions (Speech-to-Text & Text-to-Speech)
def transcribe_audio_bytes(audio_bytes: bytes) -> str | None:
    """Browser se record kiye gaye WAV audio bytes ko text mein convert karta hai."""
    recognizer = sr.Recognizer()
    audio_stream = io.BytesIO(audio_bytes)
    try:
        with sr.AudioFile(audio_stream) as source:
            audio_data = recognizer.record(source)
        return recognizer.recognize_google(audio_data, language="en-IN")
    except Exception:
        return None


async def synthesize_speech_bytes(text: str, voice: str = "hi-IN-SwaraNeural") -> bytes:
    """Text response ko MP3 bytes mein convert karta hai."""
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        communicate = edge_tts.Communicate(text, voice=voice)
        await communicate.save(tmp_path)
        with open(tmp_path, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def text_to_speech_bytes(text: str) -> bytes:
    return asyncio.run(synthesize_speech_bytes(text))


# 5. Streamlit UI
st.set_page_config(page_title="VyapaarMitra AI", page_icon="🏪", layout="centered")
st.title("🏪 VyapaarMitra – Voice Business Manager")
st.caption("Agentic AI + ChromaDB RAG + AI Voice Assistant")

# Live Inventory Table
st.subheader("📦 Live Inventory")
if os.path.exists(INVENTORY_FILE):
    st.dataframe(pd.read_csv(INVENTORY_FILE), use_container_width=True)
else:
    st.warning(f"{INVENTORY_FILE} nahi mili.")

st.divider()

# Voice & Text Input
user_query = ""
recorded_audio = st.audio_input("🎤 Bolkar puchhein (Record karein)")
if recorded_audio is not None:
    audio_signature = (recorded_audio.name, len(recorded_audio.getvalue()))
    if st.session_state.get("last_audio_sig") != audio_signature:
        st.session_state["last_audio_sig"] = audio_signature
        spoken = transcribe_audio_bytes(recorded_audio.getvalue())
        if spoken:
            st.session_state["last_voice_query"] = spoken
            st.success(f"Aapne kaha: {spoken}")
        else:
            st.session_state["last_voice_query"] = ""
            st.warning("Aawaz samajh nahi aayi, dobara try karein.")
    elif st.session_state.get("last_voice_query"):
        st.info(f"Last voice command: {st.session_state['last_voice_query']}")

text_input = st.text_input("Ya yahan type karein (e.g., 'Add 50 Maggi', 'Low stock check karo', 'Return policy kya hai?')")

if text_input.strip():
    user_query = text_input.strip()
elif st.session_state.get("last_voice_query"):
    user_query = st.session_state["last_voice_query"]

# Agent Execution
if user_query:
    with st.spinner("VyapaarMitra soch raha hai..."):
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=user_query,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "Tum VyapaarMitra ho, ek smart Indian dukaan assistant. "
                    "Chhote, clear aur helpful jawab Hinglish mein do. "
                    "Zaroorat padne par tools (search_policy, update_stock, check_low_stock, generate_bill) ka use karo."
                ),
                tools=[search_policy, update_stock, check_low_stock, generate_bill],
            ),
        )
        answer = response.text or "Jawab generate nahi ho paya."
        st.markdown(f"**VyapaarMitra:** {answer}")

        try:
            audio_reply = text_to_speech_bytes(answer)
            st.audio(audio_reply, format="audio/mp3", autoplay=True)
        except Exception:
            st.info("Audio playback is waqt available nahi hai, par text response upar diya gaya hai.")
