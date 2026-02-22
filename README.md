# Source Code RAG Example

RAG system for ingesting and querying source code using LlamaIndex with token-based code splitting.

## Features

- **Token-Based Code Splitting**: AST-aware splitting with precise token counting for better chunk control
- **Multi-Language Support**: Python, JavaScript, TypeScript, Java, C, C++, Go, Rust, YAML
- **Multi-Vector Store**: FAISS (local) or Milvus (distributed)
- **Git Integration**: Auto-clone GitHub repositories
- **Local Embeddings**: Uses Ollama for privacy
- **Deduplication**: Tracks processed commits

## Prerequisites

- Python 3.12+
- Ollama running locally with `nomic-embed-text` model
- Git installed

## Quick Start

```bash
# Clone and setup
git clone <repo-url>
cd llama_index-sourcecode-rag-example
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install tree-sitter tree-sitter-language-pack

# Start Ollama
ollama pull nomic-embed-text
ollama serve &

# Configure and ingest
export GITHUB_PAT=your_token
export OLLAMA_BASE_URL=http://localhost:11434
.venv/bin/python ingestion.py --repo-name psf/requests
```

## Configuration

```env
GITHUB_PAT=your_github_token          # Required
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_EMBED_MODEL=nomic-embed-text
VECTOR_STORE_BACKEND=faiss            # faiss or milvus
MILVUS_HOST=localhost                   # if using milvus
MILVUS_PORT=19530
```

## Supported Languages

| Extension | Language |
|------------|----------|
| `.py`, `.tf`, `.tpl` | Python |
| `.js`, `.jsx` | JavaScript |
| `.ts`, `.tsx` | TypeScript |
| `.java` | Java |
| `.c`, `.h` | C |
| `.cpp`, `.hpp`, `.cc`, `.cxx` | C++ |
| `.go` | Go |
| `.rs` | Rust |
| `.yml`, `.yaml` | YAML |

## Usage

```bash
# Single repository
python ingestion.py --repo-name owner/repo

# Multiple repositories
python ingestion.py --repo-name owner/repo1 --repo-name owner/repo2

# Use full URLs
python ingestion.py --repo-name https://github.com/owner/repo

# Load from .env file
python ingestion.py --dot-env --repo-name owner/repo
```

## Token-Based Splitting

CodeSplitter uses AST parsing with token counting:
- `count_mode='token'` - Split by token count instead of characters
- `max_tokens=512` - Maximum tokens per chunk
- Preserves code structure and syntax

## Architecture

```
ingestion.py
├── Repository Cloner (GitPython)
├── Document Loader (SimpleDirectoryReader)
├── Code Splitter (Token-based CodeSplitter)
├── Embeddings (Ollama)
└── Vector Store (FAISS/Milvus)
```

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_ingestion_orchestrator.py -v

# With coverage
pytest --cov=.
```

## Troubleshooting

**Ollama not connected**: Ensure `ollama serve` is running and port matches `OLLAMA_BASE_URL`

**Tree-sitter errors**: Install `tree-sitter-language-pack` package

**Import errors**: Activate venv: `source .venv/bin/activate`

## License

MIT