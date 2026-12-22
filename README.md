# AI Study Assistant using Agentic RAG

An AI-powered study assistant that retrieves
information from PDF documents and answers
questions using Groq LLM.

## Features

- PDF document processing
- Semantic search
- Retrieval Augmented Generation
- AI Agent with tool calling
- Topic summarization
- MCQ generation
- Streamlit chat interface

## Technology Stack

- Python
- Groq
- LangChain
- LangGraph
- Hugging Face
- FAISS
- Streamlit

## Installation

pip install -r requirements.txt

Create a .env file and configure GROQ_API_KEY.

## Run Project

Add PDF documents inside the data folder.

python ingest.py

streamlit run app.py
