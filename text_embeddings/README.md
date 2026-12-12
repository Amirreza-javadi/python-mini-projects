Text Embeddings & Semantic Search

A Python project exploring Text Embeddings, Cosine Similarity, and Semantic Search using the Sentence Transformers library.

This project demonstrates two different approaches to finding semantically similar sentences using a pre-trained embedding model.

Features

Convert text into numerical vector representations (Embeddings).

Measure semantic similarity using Cosine Similarity.

Find the closest sentence to a given query.

Perform semantic search and retrieve the Top-K matching results.

Display similarity scores for search results.

Technologies Used

Python

Sentence Transformers

PyTorch

Hugging Face

Model

This project uses:

sentence-transformers/all-MiniLM-L6-v2

A pre-trained Sentence Transformer model designed to generate meaningful sentence embeddings.

Project Structure

text_embeddings/  
 │ 
 ├── .env.example 
 ├── custom_similarity.py 
 ├── README.md 
 ├── requirements.txt 
 └── semantic_search.py 

Installation

Clone the repository:

git clone YOUR_REPOSITORY_URL 

Navigate to the project directory:

cd text_embeddings 

Install dependencies:

pip install -r requirements.txt 

Usage

1. Custom Semantic Similarity

Run:

python custom_similarity.py 

This script calculates Cosine Similarity between the query and available sentences, then returns the closest matching sentence and its similarity score.

2. Semantic Search

Run:

python semantic_search.py 

This script uses the built-in semantic_search() function to retrieve the Top-2 most semantically similar sentences.

Hugging Face Token (Optional)

A Hugging Face access token is generally not required because this project uses a publicly available model.

If authentication is needed, you can create a .env file based on .env.example and configure your token:

HF_TOKEN=your_huggingface_token 

Never upload your actual .env file or expose your access token publicly.

Key Concepts

Text Embeddings

Cosine Similarity

Semantic Similarity

Semantic Search

Vector Representations

Top-K Retrieval

Learning Purpose

This project is part of my Python Mini Projects collection, where I explore Python programming concepts and practical applications related to Artificial Intelligence.

It also provides a foundation for understanding concepts used in modern AI applications, including Retrieval-Augmented Generation (RAG).