# PaperMind AI

An AI-powered research paper assistant that uses Retrieval-Augmented Generation (RAG) to summarize documents and answer questions from uploaded papers.

## Overview

PaperMind AI helps users upload research papers and interact with them intelligently. Instead of manually reading long documents, users can generate summaries and ask natural language questions based on the document content.

The system uses document chunking, semantic embeddings, ChromaDB vector storage, and an LLM to retrieve relevant context before generating answers.

## Features

- Upload PDF documents
- Extract and chunk document text
- Generate embeddings using Sentence Transformers
- Store document chunks in ChromaDB
- Generate global document summaries
- Ask document-based questions
- Retrieve relevant chunks using semantic search
- Avoid duplicate document storage using hashing

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| Backend | Python |
| AI Framework | LangChain |
| Vector Database | ChromaDB |
| Embedding Model | sentence-transformers/all-MiniLM-L6-v2 |
| LLM | Hugging Face Inference API |

## Project Structure

```text
PaperMind/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── chunking/
│   ├── config/
│   ├── processing/
│   ├── qna/
│   ├── summariser/
│   ├── utils/
│   └── vectors/