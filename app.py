import os
import asyncio
import pandas as pd
import speech_recognition as sr
import edge_tts
import chromadb
import streamlit as st
from google import genai
from google.genai import types
from dotenv import load_dotenv

# 1. Config & Gemini Client
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY)

INVENTORY_FILE = "inventory.csv"
POLICY_FILE = "policies.txt"

# 2. RAG Setup (ChromaDB)
@st.cache_resource
def setup_rag():
    chroma_client = chromadb.Client()
    collection = chroma_client.get_or_create_collection(name="vyapaar_policies")
    
    if collection.count() == 0 and os.path.exists(POLICY_FILE):
        with open(POLICY_FILE, "r", encoding="utf-8") as f:
            text = f.read()
        chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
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
    df = pd.read_csv(INVENTORY_FILE)
    mask = df["item"].str.lower() == item_name.lower()
    if mask.any():
        df.loc[mask, "quantity"] += change_qty
        new_qty = int(df.loc[mask, "quantity"].values[0])
        df.to_csv(INVENTORY_FILE, index=False)
        return f"{item_name} ka stock update ho gaya. Nayi quantity: {new_qty}."
    return f"Item '{item_name}' inventory mein nahi mila."

def check_low_stock() -> str:
    """Un sabhi items ki list nikalne ke liye jinka stock kam (low) hai."""
    df = pd.read_csv(INVENTORY_FILE)
    low = df[df["quantity"] <= df["min_stock"]]
    if low.empty:
        return "Sabhi items ka stock sufficient hai."
    items = [f"{r['item']} ({r['quantity']} bache hain)" for _, r in low.iterrows()]
    return "Low stock items: " + ", ".join(items)

def generate_bill(item_name: str, quantity: int) -> str:
    """Customer ke liye bill calculate karne aur total amount batane ke liye tool."""
    df = pd.read_csv(INVENTORY_FILE)
    mask = df["item"].str.lower() == item_name.lower()
    if mask.any():
        price = float(df.loc[mask, "price"].values[0])
        total = price * quantity
        return f"Bill ready: {quantity} x {item_name} (@ ₹{price}) = Total ₹{total}."
    return f"Item '{item_name}' inventory mein nahi mila."

# 4. Voice Functions (Speech-to-Text & Text-to-Speech)
def listen_voice():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        st.info("Sun raha hoon... Boliye!")
        r.adjust_for_ambient_noise(source, duration=0.5)
        audio = r.listen(source)
    try:
        return r.recognize_google(audio, language="en-IN")
    except Exception:
        return None

async def generate_speech(text: str, output_file="reply.mp3"):
    communicate = edge_tts.Communicate(text, voice="hi-IN-SwaraNeural")
    await communicate.save(output_file)

# 5. Streamlit UI
st.set_page_config(page_title="VyapaarMitra AI", page_icon="🏪")
st.title("🏪 VyapaarMitra – Voice Business Manager")

# Current Inventory Table
st.subheader("📦 Live Inventory")
if os.path.exists(INVENTORY_FILE):
    st.dataframe(pd.read_csv(INVENTORY_FILE), use_container_width=True)

# Voice & Text Input
user_query = ""
col1, col2 = st.columns([3, 1])
with col1:
    text_input = st.text_input("Ya yahan type karein (e.g., 'Add 50 Maggi', 'Low stock check karo'):")
with col2:
    st.write("")
    st.write("")
    if st.button("🎤 Bolkar Puchhein"):
        spoken = listen_voice()
        if spoken:
            user_query = spoken
            st.success(f"Aapne kaha: {user_query}")
        else:
            st.warning("Aawaz samajh nahi aayi, dobara try karein.")

if text_input:
    user_query = text_input

# Agent Execution
if user_query:
    with st.spinner("VyapaarMitra soch raha hai..."):
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=user_query,
            config=types.GenerateContentConfig(
                system_instruction="Tum VyapaarMitra ho, ek smart Indian dukaan assistant. Chhote aur clear jawab Hinglish mein do. Zaroorat padne par tools (search_policy, update_stock, check_low_stock, generate_bill) ka use karo.",
                tools=[search_policy, update_stock, check_low_stock, generate_bill],
            ),
        )
        answer = response.text
        st.markdown(f"**VyapaarMitra:** {answer}")
        
        # Text-to-Speech Playback
        asyncio.run(generate_speech(answer))
        st.audio("reply.mp3", autoplay=True)