# AGENTS.md

General instructions for AI agents working on this project.

## Environment Setup

Always use `uv pip` instead of `pip` for package management:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Use dedicated virtualenv in project root:
```bash
python -m venv .venv
.venv/bin/python -m pip install ...
```

## Code Style

Keep text meaningful but compact. Avoid TL;DR explanations. Focus on actionable information.

## Key Files

- `ingestion.py` - Main ingestion script with token-based code splitting
- `prompts/` - RAG query prompts for different analysis types
- `requirements.txt` - Core dependencies
- `requirements-test.txt` - Testing dependencies

## Token-Based Code Splitting

Uses `CodeSplitter` from LlamaIndex with:
- `count_mode='token'` for token-based chunking
- `max_tokens=512` for LLM-friendly chunk sizes
- Language-specific parsers via `tree-sitter-language-pack`

Supported languages in `EXTENSION_TO_LANGUAGE` mapping. Fallback to `SentenceSplitter` for unsupported files.

## Testing

**CRITICAL**: Always run tests before committing. Must pass all tests. No exceptions.

```bash
# Run all tests
make test
# Or directly
pytest tests/ -v --tb=short

# Run specific test files
pytest tests/test_code_splitting.py -v

# Run tests in venv
.venv/bin/python -m pytest tests/ -v --tb=short
```

Test requirements:
- Tests verify code functionality and error handling
- **Must pass locally before committing**. This is mandatory.
- Use `--tb=short` for concise error output
- Skip tests requiring external services (Ollama, Milvus) if not available
- Fix any failing tests before commit

## Tree-sitter Language Support

Check available languages:
```python
from tree_sitter_language_pack import get_language
get_language('python')  # Returns language object or raises error
```

Common issues:
- Missing `tree-sitter-language-pack` - Install with pip
- Invalid language name - Check supported languages list
- Parser errors - Language might not be installed

## Git Workflow

1. Create feature branch from main
2. Make changes with compact, meaningful commits
3. Run tests successfully
4. Update documentation if needed
5. Push and create draft PR

## Dependencies

- `llama-index-core` >= 0.14.0 for CodeSplitter token support
- `tree-sitter` >= 0.25.0
- `tree-sitter-language-pack` >= 0.13.0
- `tree-sitter-c-sharp` for C# (if needed)
- `tree-sitter-yaml`, `tree-sitter-embedded-template` bundled

## Ollama Integration

Must have `nomic-embed-text` model:
```bash
ollama pull nomic-embed-text
ollama serve
```

Check availability: `curl http://localhost:11434/api/tags`

## Vector Stores

FAISS (default): Local, file-based in `faiss-data/`
Milvus: Distributed, requires server setup at `MILVUS_HOST:MILVUS_PORT`

## Prompt Templates

Located in `prompts/` directory:
- `code_analysis.txt` - Architecture and structure insights
- `bug_detection.txt` - Bug finding and edge cases
- `documentation.txt` - Documentation generation
- `refactoring.txt` - Code improvement suggestions
- `security_review.txt` - Security vulnerability analysis

Use these as system prompts when querying the RAG system.

## Common Patterns

Document metadata includes:
- `commit_sha` - Git commit hash
- `repo` - Repository name
- `file_path` - Relative file path

Language detection: Get from file extension using `get_splitter_for_file()`.

Error handling: Catch exceptions, log meaningful messages, use graceful fallbacks.