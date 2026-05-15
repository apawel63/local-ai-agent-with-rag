# Local AI Agent Tutorial: Restaurant Review Q&A System

## Overview

This project demonstrates how to build a sophisticated **Retrieval-Augmented Generation (RAG)** system using local AI models and vector databases. The application creates an interactive Q&A agent that can answer questions about a pizza restaurant based on customer reviews, providing contextually relevant responses powered by semantic search and large language models.

## What This Project Does

The Local AI Agent Tutorial implements a complete RAG pipeline that:

1. **Ingests and Vectorizes Data**: Converts restaurant reviews from a CSV file into vector embeddings using Ollama's embedding models
2. **Stores in Vector Database**: Persists the vectorized reviews in a local ChromaDB instance for efficient similarity search
3. **Performs Semantic Search**: When a user asks a question, the system embeds the query and retrieves the most relevant reviews using cosine similarity
4. **Generates Contextual Responses**: Passes the retrieved reviews to a local LLM (Llama 3.2) along with the user's question to generate informed, context-aware answers
5. **Provides Interactive Interface**: Offers a command-line interface for continuous Q&A sessions about the restaurant

## Architecture

```
User Question → Embedding Model → Vector Search → Top-K Reviews → LLM → Contextual Answer
     ↓              ↓                    ↓              ↓           ↓
  "How's the        Query Vector      Similarity      Relevant     Llama 3.2
   service?"      (mxbai-embed-large)  Search        Reviews       generates
                                                        ↓           response
                                                   ChromaDB Vector Store
```

### Key Components

- **LangChain Framework**: Orchestrates the RAG pipeline and manages LLM interactions
- **Ollama Integration**: Provides local LLM inference and embedding generation
- **ChromaDB**: Local vector database for storing and retrieving review embeddings
- **Pandas**: Data processing for CSV review ingestion
- **Semantic Search**: Cosine similarity-based retrieval of relevant reviews

## Features

- **Local AI Processing**: All AI operations run locally - no API keys or cloud dependencies required
- **Contextual Q&A**: Answers are grounded in actual customer reviews, ensuring accuracy and relevance
- **Efficient Retrieval**: Vector similarity search enables sub-second lookup of relevant information
- **Interactive Experience**: Command-line interface supports continuous conversation
- **Persistent Storage**: Vector database persists across sessions for immediate startup
- **Extensible Design**: Easily adaptable to other domains (product reviews, documentation, etc.)

## Prerequisites

### System Requirements
- Python 3.8 or higher
- Windows/Linux/macOS
- At least 8GB RAM (16GB recommended for optimal performance)
- Sufficient disk space for Ollama models (~4GB for Llama 3.2 + embeddings)

### Software Dependencies
1. **Python**: Download from [python.org](https://www.python.org/downloads/)
2. **Ollama**: Local AI model runtime - download from [ollama.com](https://ollama.com/download)

## Installation

### 1. Clone/Download the Project
Create a new directory for the project and place all files in it.

### 2. Set Up Python Environment
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Install and Configure Ollama
1. Download and install Ollama from [ollama.com](https://ollama.com/download)
2. Pull required models:
```bash
# Main LLM for question answering
ollama pull llama3.2

# Embedding model for vector search
ollama pull mxbai-embed-large
```

### 5. Windows Execution Policy (Windows Only)
If you encounter execution policy errors, run PowerShell as Administrator and execute:
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

## Usage

### Running the Application
1. Ensure Ollama is running in the background
2. Activate your virtual environment
3. Run the main application:
```bash
python main.py
```

### Interactive Q&A
The application provides a command-line interface:
```
-------------------------------
Ask your question (q to quit):
```

Example questions you can ask:
- "How is the pizza quality?"
- "What do customers say about service?"
- "Are there good options for vegetarians?"
- "How much does pizza typically cost?"
- "What's the best dish to order?"

Type `q` to quit the application.

## How It Works

### Data Processing Pipeline

1. **Review Ingestion**: The system reads `realistic_restaurant_reviews.csv` containing customer reviews with titles, dates, ratings, and review text.

2. **Document Creation**: Each review is converted into a LangChain `Document` object containing:
   - `page_content`: Combined title and review text (used for semantic search)
   - `metadata`: Rating and date information
   - `id`: Unique identifier

3. **Vector Embedding**: The `mxbai-embed-large` model converts text content into high-dimensional vectors that capture semantic meaning.

4. **Database Storage**: Vectors are stored in ChromaDB with persistence to disk, allowing the database to survive application restarts.

### Query Processing Pipeline

1. **Question Embedding**: User questions are converted to vectors using the same embedding model.

2. **Similarity Search**: ChromaDB performs cosine similarity search to find the top 5 most relevant reviews.

3. **Context Assembly**: Retrieved reviews are formatted and passed to the LLM as context.

4. **Response Generation**: Llama 3.2 generates a response using both the question and relevant review context.

## File Structure

```
Local AI Agent Tutorial/
├── main.py                 # Main application and Q&A interface
├── vector.py               # Vector database setup and retrieval logic
├── requirements.txt        # Python dependencies
├── notes.txt              # Setup instructions and notes
├── realistic_restaurant_reviews.csv  # Sample restaurant review data
├── chroma_langchain_db/   # Persistent vector database (auto-generated)
│   ├── chroma.sqlite3
│   └── [collection_id]/
└── README.md              # This file
```

## Configuration

### Vector Search Parameters
In `vector.py`, you can adjust the retrieval parameters:
```python
retriever = vector_store.as_retriever(
    search_kwargs={"k": 5}  # Number of reviews to retrieve (default: 5)
)
```

### LLM Configuration
In `main.py`, you can modify the model and prompt:
```python
model = OllamaLLM(model="llama3.2")  # Change model here
```

## Troubleshooting

### Common Issues

**Ollama Connection Error**
- Ensure Ollama is running: `ollama serve`
- Verify models are downloaded: `ollama list`

**Import Errors**
- Confirm virtual environment is activated
- Reinstall dependencies: `pip install -r requirements.txt`

**Vector Database Issues**
- Delete `chroma_langchain_db/` folder to reset the database
- Ensure write permissions in the project directory

**Memory Issues**
- Close other applications to free up RAM
- Consider using smaller models if available

### Performance Optimization

- **Model Selection**: Try `llama3.2:1b` for faster inference on lower-end hardware
- **Retrieval Count**: Reduce `k` parameter for faster searches
- **Batch Processing**: For large datasets, consider batch embedding

## Extending the Project

### Adding New Data
1. Replace `realistic_restaurant_reviews.csv` with your own review data
2. Ensure CSV has columns: `Title`, `Date`, `Rating`, `Review`
3. Delete the `chroma_langchain_db/` folder to rebuild the vector database

### Changing Domains
Modify the prompt template in `main.py` to adapt to different types of content:
```python
template = """
You are an expert in answering questions about [YOUR_DOMAIN]

Here are some relevant documents: {documents}

Here is the question to answer: {question}
"""
```

### Adding Features
- **Web Interface**: Integrate with Flask/Django for a web-based Q&A system
- **Multiple Data Sources**: Extend to handle PDFs, web pages, or databases
- **Conversation Memory**: Add chat history for multi-turn conversations
- **Evaluation Metrics**: Implement RAG evaluation using frameworks like RAGAS

## Learning Outcomes

This tutorial demonstrates key concepts in modern AI applications:

- **Retrieval-Augmented Generation (RAG)**: Combining retrieval systems with generative AI
- **Vector Databases**: Efficient storage and search of semantic embeddings
- **Local AI Deployment**: Running LLMs without cloud dependencies
- **Semantic Search**: Finding relevant information using meaning rather than keywords
- **Prompt Engineering**: Crafting effective prompts for LLM interactions

## Dependencies

- **langchain**: Framework for LLM applications and RAG pipelines
- **langchain-ollama**: Ollama integration for LangChain
- **langchain-chroma**: ChromaDB integration for vector storage
- **pandas**: Data manipulation and CSV processing

## License

This project is provided as-is for educational purposes. Feel free to modify and extend it for your own use cases.

## Contributing

This is an educational tutorial project. For improvements or extensions, consider:
- Adding more comprehensive error handling
- Implementing evaluation metrics
- Creating a web-based interface
- Supporting additional file formats

---

**Happy Learning!** This project serves as a foundation for understanding how modern AI applications combine retrieval systems with generative models to provide accurate, context-aware responses.