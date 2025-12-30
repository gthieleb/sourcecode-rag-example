# Source Code RAG Example

A Retrieval-Augmented Generation (RAG) system for ingesting and querying source code repositories using LlamaIndex, vector databases, and Ollama embeddings.

## Features

- **Multi-Vector Store Support**: Choose between FAISS and Milvus for vector storage
- **Git Repository Ingestion**: Clone and process GitHub repositories automatically
- **Code-Aware Parsing**: Specialized code splitting and text processing for better semantic understanding
- **Embedding Integration**: Uses Ollama for local embedding generation
- **Environment Configuration**: Flexible configuration via environment variables
- **Tracking System**: Keeps track of ingested repositories to avoid duplicates

## Prerequisites

- Python 3.8+
- Ollama running locally (default: `http://localhost:11434`)
- Git installed
- GitHub Personal Access Token (for private repositories)

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd sourcecode-rag-example
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
```bash
cp .env.example .env
# Edit .env with your configuration
```

## Configuration

Edit the [`.env`](.env) file with the following variables:

```env
# Required: GitHub Personal Access Token
GITHUB_PAT=your_github_token_here

# Ollama Configuration (optional - defaults shown)
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_EMBED_MODEL=nomic-embed-text

# Vector Store Backend (faiss or milvus)
VECTOR_STORE_BACKEND=faiss

# Milvus Configuration (if using milvus backend)
MILVUS_HOST=localhost
MILVUS_PORT=19530

# Collection Naming Strategy
COLLECTION_NAME_STRATEGY=repo_name
TRACKING_COLLECTION=repo_ingest_tracking
```

## Usage

### Basic Repository Ingestion

Ingest a single repository:

```bash
python ingestion.py <github_repo_url>
```

Example:
```bash
python ingestion.py https://github.com/user/repository
```

### Command Line Options

The [`ingestion.py`](ingestion.py) script supports various options:

- **Repository URL**: GitHub repository URL to ingest
- **Custom configuration**: Override environment variables via command line
- **Vector store selection**: Choose between FAISS and Milvus backends

## Architecture

### Components

1. **Repository Cloning**: Uses GitPython to clone repositories to a local work directory
2. **Code Parsing**: Employs LlamaIndex's CodeSplitter for intelligent code chunking
3. **Embeddings**: Generates embeddings using Ollama's embedding models
4. **Vector Storage**: Stores embeddings in either FAISS or Milvus vector databases
5. **Tracking**: Maintains JSON-based tracking of processed repositories

### File Structure

```
├── ingestion.py          # Main ingestion script
├── requirements.txt      # Python dependencies
├── .env.example         # Environment configuration template
├── .env                 # Your environment configuration
├── .gitignore          # Git ignore patterns
├── faiss-data/         # FAISS vector store data
└── work/               # Temporary repository clones
```

## Vector Store Backends

### FAISS (Default)
- **Pros**: Fast, local, no external dependencies
- **Cons**: Single-machine, limited scalability
- **Use case**: Development, small to medium datasets

### Milvus
- **Pros**: Distributed, scalable, production-ready
- **Cons**: Requires separate Milvus server installation
- **Use case**: Production environments, large datasets

## Development

### Running Ollama

Ensure Ollama is running with an embedding model:

```bash
# Install and start Ollama
ollama pull nomic-embed-text
ollama serve
```

### Environment Setup

For development, copy the environment template and customize:

```bash
cp .env.example .env
# Edit .env with your GitHub PAT and preferred settings
```

## License

MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## Troubleshooting

### Common Issues

**Ollama Connection Error**:
- Ensure Ollama is running on the configured port
- Check `OLLAMA_BASE_URL` in your `.env` file

**GitHub Authentication Error**:
- Verify your `GITHUB_PAT` is valid and has appropriate permissions
- For private repositories, ensure the token has repo access

**Vector Store Issues**:
- For FAISS: Check disk space and write permissions in `faiss-data/`
- For Milvus: Ensure Milvus server is running and accessible

### Logs and Debugging

The script provides detailed logging. Run with verbose output to diagnose issues:

```bash
python ingestion.py --verbose <repository_url>