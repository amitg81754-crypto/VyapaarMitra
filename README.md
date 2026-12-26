# VyapaarMitra – Voice-First Business & Inventory Manager

**VyapaarMitra** is a voice-first AI business assistant built for small retailers and shop owners to manage inventory, generate bills, check policy rules, and interact hands-free using natural speech and text.

## Project Idea & Aim
Small business owners often rely on manual registers or time-consuming typing and struggle to quickly look up policies or tax rules. The aim of **VyapaarMitra** is to make daily shop operations faster, simpler, and hands-free by combining **Agentic AI**, **Retrieval-Augmented Generation (RAG)**, and an **AI Voice Agent** in a single Streamlit application.

## Key Features & Mandatory Components

### 1. Agentic AI (Tool Calling)
Instead of acting only as a Q&A chatbot, the Gemini-powered agent selects and executes Python tools based on user intent:
- **Inventory Updates (`update_stock`):** Adds or removes stock quantities in `inventory.csv`.
- **Low-Stock Alerts (`check_low_stock`):** Identifies items at or below their minimum stock threshold.
- **Billing (`generate_bill`):** Calculates item totals and prepares bill summaries from inventory pricing.
- **Policy Retrieval Tool (`search_policy`):** Queries the ChromaDB knowledge base when policy, GST, or vendor information is needed.

### 2. Retrieval-Augmented Generation (RAG)
- Loads shop policies, GST guidelines, return rules, and vendor details from `policies.txt`.
- Splits text into chunks and stores them in **ChromaDB** for semantic similarity retrieval before generating context-grounded answers.

### 3. AI Voice Agent
- **Speech-to-Text (STT):** Captures voice input via microphone using `SpeechRecognition`.
- **LLM + Agent Reasoning:** Processes commands and invokes tools/RAG using Google Gemini (`google-genai`).
- **Text-to-Speech (TTS):** Converts the generated response into speech using `edge-tts` and plays the audio in the app.

## Project Structure
```text
VyapaarMitra/
├── app.py
├── inventory.csv
├── policies.txt
├── requirements.txt
└── README.md
