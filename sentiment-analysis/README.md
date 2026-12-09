Sentiment Analysis

A Python project that explores two different approaches to sentiment analysis using Large Language Models (LLMs) and Transformer-based models.

The project implements two independent analyzers to classify text into three sentiment categories: Positive, Negative, and Neutral.

Features

Sentiment classification using two different approaches.

LLM-based analysis through the Groq API.

Zero-shot classification using Hugging Face Transformers.

Sentiment scores for each category in the Transformer-based approach.

Simple and reusable Python classes.

Approaches

1. LLM-Based Sentiment Analysis

Uses the Groq API through the OpenAI Python SDK and the GPT-OSS-20B model.

Model: openai/gpt-oss-20b

API Provider: Groq

Approach: Prompt-based classification

Output: Predicted sentiment label

2. Transformer-Based Sentiment Analysis

Uses Hugging Face Transformers with a pre-trained DistilBERT model fine-tuned on the Multi-Genre Natural Language Inference (MNLI) task.

Model: typeform/distilbert-base-uncased-mnli

Approach: Zero-shot classification

Output: Predicted sentiment and scores for all three categories.

Technologies Used

Python

OpenAI Python SDK

Groq API

Hugging Face Transformers

PyTorch

Python-dotenv

Project Structure

sentiment-analysis/
 │ 
 ├── groq_analyzer.py 
 ├── hf_analyzer.py 
 ├── requirements.txt 
 ├── .env.example 
 ├── .gitignore 
 └── README.md 

Installation

Clone the repository:

git clone <https://github.com/Amirreza-javadi> 

Navigate to the project directory:

cd sentiment-analysis 

Install the dependencies:

pip install -r requirements.txt 

Environment Setup

Create a .env file in the project root and add your Groq API key:

GROQ_API_KEY=your_api_key_here
HF_TOKEN = your_hf_token_here


You can obtain an API key from the Groq Console.

Note: The Hugging Face analyzer does not require an API key. The model is downloaded automatically when first used.

Usage

Run the Groq Analyzer

python groq_analyzer.py 

Run the Hugging Face Analyzer

python hf_analyzer.py 

Enter a text when prompted to receive its sentiment classification.

Example Output

Input:

This movie is great! I really enjoyed it. 

Groq Analyzer:

Sentiment: positive 

Hugging Face Analyzer:

Predicted Sentiment: positive
 Sentiment Scores:
  Positive: [score]%
   Negative: [score]%
    Neutral: [score]% 

Note: The scores above are represented as placeholders. Actual scores depend on the model's output.

Purpose

This project explores two different approaches to solving the same NLP task and demonstrates how LLM-based and Transformer-based models can be used for sentiment classification.