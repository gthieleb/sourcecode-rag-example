import argparse
import os, shutil
import time
import json
from pathlib import Path
from typing import Iterable, List, Tuple

from git import Repo

# Conditionally import dotenv
try:
    from dotenv import load_dotenv

    DOTENV_AVAILABLE = True
except ImportError:
    DOTENV_AVAILABLE = False
from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    VectorStoreIndex,
    StorageContext,
    Document,
)
from llama_index.core.node_parser import CodeSplitter
from llama_index.core.text_splitter import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding

# Environment variables will be loaded after argument parsing
GITHUB_PAT = None
OLLAMA_BASE_URL = None
OLLAMA_EMBED_MODEL = None
VECTOR_STORE_BACKEND = None
MILVUS_HOST = None
MILVUS_PORT = None
INGEST_COLLECTION_NAME_STRATEGY = None
TRACKING_COLLECTION = None


def get_code_splitter(language: str) -> CodeSplitter:
    """
    Get or create a CodeSplitter instance for the given language.

    Uses token-based splitting with count_mode='token' for precise control
    over chunk sizes when working with language models.
    """
    if language not in CODE_SPLITTERS:
        CODE_SPLITTERS[language] = CodeSplitter(
            language=language,
            chunk_lines=40,
            chunk_lines_overlap=15,
            max_chars=1500,
            count_mode="token",
            max_tokens=512,
        )
    return CODE_SPLITTERS[language]


def get_splitter_for_file(file_path: str):
    """
    Get appropriate splitter for a file based on its extension.
    Returns CodeSplitter for code files, SentenceSplitter for others.
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext in EXTENSION_TO_LANGUAGE:
        language = EXTENSION_TO_LANGUAGE[ext]
        try:
            return get_code_splitter(language)
        except Exception as e:
            print(f"Warning: Could not create CodeSplitter for {language}: {e}")
            return FALLBACK_SPLITTER
    else:
        return FALLBACK_SPLITTER


# File extension to language mapping for CodeSplitter
EXTENSION_TO_LANGUAGE = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".go": "go",
    ".rs": "rust",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".tf": "python",
    ".tpl": "python",
}

# Fallback splitter for non-code files
FALLBACK_SPLITTER = SentenceSplitter(chunk_size=1200, chunk_overlap=200)

# Code splitter instances cache
CODE_SPLITTERS = {}


def load_environment_variables():
    """Load environment variables after dotenv is loaded"""
    global GITHUB_PAT, OLLAMA_BASE_URL, OLLAMA_EMBED_MODEL, VECTOR_STORE_BACKEND
    global \
        MILVUS_HOST, \
        MILVUS_PORT, \
        INGEST_COLLECTION_NAME_STRATEGY, \
        TRACKING_COLLECTION

    GITHUB_PAT = os.environ["GITHUB_PAT"]
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    VECTOR_STORE_BACKEND = os.getenv("VECTOR_STORE_BACKEND", "faiss")
    MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
    MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")
    INGEST_COLLECTION_NAME_STRATEGY = os.getenv("COLLECTION_NAME_STRATEGY", "repo_name")
    TRACKING_COLLECTION = os.getenv("TRACKING_COLLECTION", "repo_ingest_tracking")


# Conditional imports will be done after environment variables are loaded
def load_vector_store_imports():
    """Load vector store imports based on backend configuration"""
    global \
        MilvusVectorStore, \
        Collection, \
        CollectionSchema, \
        DataType, \
        FieldSchema, \
        connections, \
        utility
    global FaissVectorStore, faiss

    if VECTOR_STORE_BACKEND == "milvus":
        from llama_index.vector_stores.milvus import MilvusVectorStore
        from pymilvus import (
            Collection,
            CollectionSchema,
            DataType,
            FieldSchema,
            connections,
            utility,
        )
    elif VECTOR_STORE_BACKEND == "faiss":
        from llama_index.vector_stores.faiss import FaissVectorStore
        import faiss


# not used
def connect_milvus(retries: int = 10, delay: float = 3.0) -> None:
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            connections.connect(alias="default", host=MILVUS_HOST, port=MILVUS_PORT)
            return
        except Exception as exc:  # pymilvus raises MilvusException or ConnectionError
            last_error = exc
            print(
                f"Milvus connection attempt {attempt}/{retries} failed: {exc}. Retrying in {delay}s...",
                flush=True,
            )
            time.sleep(delay)
    raise last_error  # type: ignore[misc]


def ensure_tracking_collection():
    if VECTOR_STORE_BACKEND == "milvus":
        if not utility.has_collection(TRACKING_COLLECTION):
            fields = [
                FieldSchema(
                    name="id", dtype=DataType.INT64, is_primary=True, auto_id=True
                ),
                FieldSchema(name="payload", dtype=DataType.JSON),
            ]
            schema = CollectionSchema(
                fields, description="Tracks repo + commit ingests"
            )
            Collection(name=TRACKING_COLLECTION, schema=schema)
        collection = Collection(TRACKING_COLLECTION)
        collection.load()
        return collection
    else:
        # For FAISS, use a simple JSON file for tracking in faiss-data folder
        tracking_file = Path("./faiss-data") / f"{TRACKING_COLLECTION}.json"
        tracking_file.parent.mkdir(parents=True, exist_ok=True)
        if not tracking_file.exists():
            tracking_file.write_text("[]")
        return tracking_file


def mark_ingested(repo_name: str, collection: str, commit_sha: str) -> None:
    if VECTOR_STORE_BACKEND == "milvus":
        collection_obj = ensure_tracking_collection()
        payload = {
            "repo": repo_name,
            "collection": collection,
            "commit_sha": commit_sha,
        }
        collection_obj.insert([[payload]])
    else:
        # For FAISS, append to JSON file
        tracking_file = ensure_tracking_collection()
        try:
            data = json.loads(tracking_file.read_text())
        except (json.JSONDecodeError, FileNotFoundError):
            data = []

        payload = {
            "repo": repo_name,
            "collection": collection,
            "commit_sha": commit_sha,
        }
        data.append(payload)
        tracking_file.write_text(json.dumps(data, indent=2))


def already_ingested(repo_name: str, collection: str, commit_sha: str) -> bool:
    if VECTOR_STORE_BACKEND == "milvus":
        collection_obj = ensure_tracking_collection()
        expr = (
            f'payload.repo == "{repo_name}" && '
            f'payload.commit_sha == "{commit_sha}" && '
            f'payload.collection == "{collection}"'
        )
        results = collection_obj.query(expr=expr, output_fields=["payload"], limit=1)
        return len(results) > 0
    else:
        # For FAISS, check JSON file
        tracking_file = ensure_tracking_collection()
        try:
            data = json.loads(tracking_file.read_text())
        except (json.JSONDecodeError, FileNotFoundError):
            return False

        for entry in data:
            if (
                entry.get("repo") == repo_name
                and entry.get("collection") == collection
                and entry.get("commit_sha") == commit_sha
            ):
                return True
        return False


def clone(repo_https: str, dest: Path) -> str:
    print(f"Starting clone operation for: {repo_https}")
    print(f"Destination directory: {dest}")

    if dest.exists():
        print(f"Removing existing directory: {dest}")
        shutil.rmtree(dest)

    try:
        # Create authenticated URL (without showing the token in logs)
        if GITHUB_PAT:
            safe = repo_https.replace("https://", f"https://{GITHUB_PAT}@")
            print(f"Using authenticated clone (PAT configured)")
        else:
            safe = repo_https
            print(f"Using public clone (no PAT)")

        print(f"Cloning repository to: {dest}")
        repo = Repo.clone_from(safe, str(dest))
        commit_sha = repo.head.commit.hexsha
        print(f"Clone successful! Commit SHA: {commit_sha}")

        # Verify files were cloned
        files_count = len(list(dest.rglob("*")))
        print(f"Files in cloned repository: {files_count}")

        return commit_sha

    except Exception as e:
        print(f"ERROR during clone operation:")
        print(f"  Repository URL: {repo_https}")
        print(f"  Destination: {dest}")
        print(f"  Error type: {type(e).__name__}")
        print(f"  Error message: {str(e)}")
        raise


def ingest(repo_name: str, repo_https: str, collection: str):
    workdir = Path("./work") / repo_name.replace("/", "__")
    commit_sha = clone(repo_https, workdir)

    if already_ingested(repo_name, collection, commit_sha):
        print(
            f"Skip repo={repo_name} collection={collection} commit={commit_sha} (already ingested)"
        )
        return

    # LlamaIndex embeddings via Ollama
    Settings.embed_model = OllamaEmbedding(
        model_name=OLLAMA_EMBED_MODEL,
        base_url=OLLAMA_BASE_URL,
    )

    # Only index relevant file types
    print(f"Scanning directory for indexable files: {workdir}")

    # Check what files actually exist in the directory
    all_files = list(workdir.rglob("*"))
    print(f"Total files found in repo: {len(all_files)}")

    # Show file extensions found
    extensions = set()
    for file_path in all_files:
        if file_path.is_file():
            ext = file_path.suffix.lower()
            if ext:
                extensions.add(ext)
    print(f"File extensions found: {sorted(extensions)}")

    required_extensions = [
        ".tf",
        ".yml",
        ".yaml",
        ".tpl",
        ".md",
        ".py",
        ".txt",
        ".jsx",
        ".tsx",
        ".js",
        ".ts",
        ".java",
        ".c",
        ".cpp",
        ".h",
        ".hpp",
        ".go",
        ".rs",
    ]
    extensionless_files = ["README", "LICENSE", "CHANGELOG", "CONTRIBUTING", "INSTALL"]
    print(f"Required extensions: {required_extensions}")
    print(f"Accepted extensionless files: {extensionless_files}")

    # Check for matching files
    matching_files = []
    for file_path in all_files:
        if file_path.is_file():
            # Check extension-based files
            if file_path.suffix.lower() in required_extensions:
                matching_files.append(str(file_path.relative_to(workdir)))
            # Check common extensionless files
            elif file_path.name.upper() in extensionless_files:
                matching_files.append(str(file_path.relative_to(workdir)))

    print(f"Matching files found: {len(matching_files)}")
    if matching_files:
        print("Sample matching files:")
        for f in matching_files[:5]:  # Show first 5
            print(f"  - {f}")
    else:
        print("No files found matching required extensions!")
        print("This will cause SimpleDirectoryReader to fail.")

    # Create custom file filter function
    def file_filter(file_path):
        path = Path(file_path)
        # Accept files with required extensions
        if path.suffix.lower() in required_extensions:
            return True
        # Accept common extensionless files
        if path.name.upper() in extensionless_files:
            return True
        return False

    reader = SimpleDirectoryReader(
        input_dir=str(workdir),
        recursive=True,
        file_extractor=None,  # Use default extractors
        exclude_hidden=True,
        # Remove required_exts since we're using custom filtering
    )

    # Manually filter files since SimpleDirectoryReader doesn't have custom filter option
    # We'll need to load all files and filter ourselves
    all_docs = []
    try:
        # First try with no extension filtering to see all files
        temp_reader = SimpleDirectoryReader(
            input_dir=str(workdir),
            recursive=True,
            exclude_hidden=True,
        )
        temp_docs = temp_reader.load_data()

        # Now filter the documents based on our criteria
        for doc in temp_docs:
            if file_filter(doc.metadata.get("file_path", "")):
                all_docs.append(doc)

        if len(all_docs) == 0:
            print(
                f"\033[91m🚨 ERROR: No supported files found after filtering! 📁❌\033[0m"
            )
            print(f"\033[91m   Repository: {repo_name}\033[0m")
            print(f"\033[91m   Directory: {workdir}\033[0m")
            print(f"\033[91m   Required extensions: {required_extensions}\033[0m")
            print(f"\033[91m   Extensionless files: {extensionless_files}\033[0m")
            return

        print(f"Documents loaded after filtering: {len(all_docs)}")
        docs = all_docs

    except ValueError as e:
        if "No files found" in str(e):
            print(
                f"\033[91m🚨 ERROR: SimpleDirectoryReader found no valid files! 📁❌\033[0m"
            )
            print(f"\033[91m   Repository: {repo_name}\033[0m")
            print(f"\033[91m   Directory: {workdir}\033[0m")
            print(
                f"\033[91m   This usually means the repository has no supported file types.\033[0m"
            )
            print(f"\033[91m   Supported extensions: {required_extensions}\033[0m")
            print(f"\033[91m   Supported extensionless: {extensionless_files}\033[0m")
        else:
            print(f"\033[91m🚨 ERROR: Unexpected file loading error! ⚠️\033[0m")
            print(f"\033[91m   {str(e)}\033[0m")
        return

    except Exception as e:
        print(f"\033[91m🚨 ERROR: Failed to load documents! 💥\033[0m")
        print(f"\033[91m   Error type: {type(e).__name__}\033[0m")
        print(f"\033[91m   Error message: {str(e)}\033[0m")
        return

    # Add global metadata like commit
    for d in all_docs:
        d.metadata["commit_sha"] = commit_sha
        d.metadata["repo"] = repo_name

    # Split documents using appropriate splitters based on file type
    print(f"Splitting {len(all_docs)} documents using token-based code splitting...")
    all_nodes = []
    for doc in all_docs:
        file_path = doc.metadata.get("file_path", "")
        splitter = get_splitter_for_file(file_path)
        try:
            nodes = splitter.get_nodes_from_documents([doc])
            all_nodes.extend(nodes)
        except Exception as e:
            print(f"Warning: Failed to split {file_path}: {e}, using fallback")
            nodes = FALLBACK_SPLITTER.get_nodes_from_documents([doc])
            all_nodes.extend(nodes)

    print(f"Created {len(all_nodes)} nodes from {len(all_docs)} documents")

    # Create vector store based on backend
    if VECTOR_STORE_BACKEND == "milvus":
        vector_store = MilvusVectorStore(
            host=MILVUS_HOST,
            port=MILVUS_PORT,
            collection_name=collection,
            overwrite=True,  # for minimal start; later do incremental updates
        )
    elif VECTOR_STORE_BACKEND == "faiss":
        # Create FAISS index directory in dedicated faiss data folder
        faiss_dir = Path("./faiss-data") / collection
        faiss_dir.mkdir(parents=True, exist_ok=True)

        # Create FAISS index - we'll use a flat index for simplicity
        # The dimension will be set automatically when first vectors are added
        d = 768  # Default dimension for nomic-embed-text model
        faiss_index = faiss.IndexFlatL2(d)

        vector_store = FaissVectorStore(faiss_index=faiss_index)
    else:
        raise ValueError(f"Unsupported vector store backend: {VECTOR_STORE_BACKEND}")

    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    try:
        index = VectorStoreIndex(
            nodes=all_nodes,
            storage_context=storage_context,
            show_progress=True,
        )

        print(
            f"Ingested repo={repo_name} collection={collection} commit={commit_sha} nodes={len(index.docstore.docs)}"
        )
        mark_ingested(repo_name, collection, commit_sha)

    except ConnectionError as e:
        if "Ollama" in str(e):
            print(f"\033[91m🚨 ERROR: Cannot connect to Ollama! 🦙❌\033[0m")
            print(
                f"\033[91m   Ollama service is not running on {OLLAMA_BASE_URL}\033[0m"
            )
            print(
                f"\033[91m   Please start Ollama service or check configuration.\033[0m"
            )
            print(f"\033[91m   Error: {str(e)}\033[0m")
        else:
            print(f"\033[91m🚨 ERROR: Connection error! 🌐❌\033[0m")
            print(f"\033[91m   Error: {str(e)}\033[0m")
        return

    except Exception as e:
        print(f"\033[91m🚨 ERROR: Failed to create vector index! 🗂️💥\033[0m")
        print(f"\033[91m   Repository: {repo_name}\033[0m")
        print(f"\033[91m   Collection: {collection}\033[0m")
        print(f"\033[91m   Backend: {VECTOR_STORE_BACKEND}\033[0m")
        print(f"\033[91m   Error type: {type(e).__name__}\033[0m")
        print(f"\033[91m   Error message: {str(e)}\033[0m")
        return


def _collection_name_for(repo_name: str) -> str:
    if INGEST_COLLECTION_NAME_STRATEGY == "repo_name":
        return repo_name.replace("/", "_")
    return INGEST_COLLECTION_NAME_STRATEGY


def _parse_repo_specs(specs: str) -> List[Tuple[str, str, str]]:
    repos: List[Tuple[str, str, str]] = []
    for entry in specs.split():
        normalized = entry.strip()
        if not normalized:
            continue
        if normalized.startswith("https://"):
            repo_https = normalized
            if repo_https.endswith(".git"):
                repo_name = repo_https[len("https://github.com/") : -4]
            else:
                repo_name = repo_https[len("https://github.com/") :]
                repo_https = f"{repo_https}.git"
        else:
            repo_name = normalized
            repo_https = f"https://github.com/{repo_name}.git"
        repos.append((repo_name, repo_https, _collection_name_for(repo_name)))
    return repos


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ingest GitHub repositories into Milvus"
    )
    parser.add_argument(
        "--repo-name",
        dest="repo_name",
        action="append",
        default=[],
        help="Single repo spec (owner/repo or https URL). Provide multiple times for multiple repos.",
    )
    parser.add_argument(
        "--repo-names",
        "--github-repos",
        dest="repo_names",
        default=None,
        help="Whitespace-separated list of repo specs (owner/repo or https URLs).",
    )
    parser.add_argument(
        "--dot-env",
        dest="use_dotenv",
        action="store_true",
        help="Load environment variables from .env file using python-dotenv",
    )

    args = parser.parse_args()

    # Load .env file if requested and dotenv is available
    if args.use_dotenv:
        if not DOTENV_AVAILABLE:
            print(
                "Error: python-dotenv is not installed. Install it with: pip install python-dotenv"
            )
            exit(1)
        load_dotenv()
        print("Loaded environment variables from .env file")

    # Load environment variables (after potential dotenv loading)
    try:
        load_environment_variables()
        print(
            f"Environment variables loaded successfully. GITHUB_PAT: {'*' * len(GITHUB_PAT) if GITHUB_PAT else 'Not set'}"
        )
        print(f"OLLAMA_BASE_URL: {OLLAMA_BASE_URL}")
        print(f"VECTOR_STORE_BACKEND: {VECTOR_STORE_BACKEND}")

        # Load vector store imports based on backend
        load_vector_store_imports()
        print(f"Vector store imports loaded for backend: {VECTOR_STORE_BACKEND}")

    except KeyError as e:
        print(f"Error: Required environment variable {e} is not set.")
        print(
            "Make sure to set GITHUB_PAT environment variable or use --dot-env flag with .env file."
        )
        exit(1)

    repo_spec_env = os.getenv("GITHUB_REPOS", "").strip()
    repo_spec_sources: List[str] = []
    if repo_spec_env:
        repo_spec_sources.append(repo_spec_env)
    if args.repo_names:
        repo_spec_sources.append(args.repo_names)
    repo_spec_sources.extend(args.repo_name)

    repos: List[Tuple[str, str, str]] = []
    if repo_spec_sources:
        for chunk in repo_spec_sources:
            repos.extend(_parse_repo_specs(chunk))
    elif args.legacy_args:
        if len(args.legacy_args) != 3:
            parser.error(
                "Legacy positional usage requires exactly three values: <repo_name> <repo_https> <collection>"
            )
        repos.append((args.legacy_args[0], args.legacy_args[1], args.legacy_args[2]))
    else:
        parser.error(
            "Provide at least one repo via --repo-name, --repo-names/--github-repos, legacy positional args, or GITHUB_REPOS env var"
        )

    for repo_name, repo_https, collection in repos:
        # Each repo gets its own workdir
        workdir = Path("./work") / repo_name.replace("/", "__")
        workdir.mkdir(parents=True, exist_ok=True)
        ingest(repo_name, repo_https, collection)
