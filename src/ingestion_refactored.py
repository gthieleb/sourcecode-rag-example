"""
Refactored sourcecode RAG ingestion system with class-based architecture.
"""
import argparse
import os
import shutil
import time
import json
from pathlib import Path
from typing import Iterable, List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
from abc import ABC, abstractmethod

from git import Repo
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex, StorageContext
from llama_index.core.node_parser import CodeSplitter
from llama_index.core.text_splitter import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding


@dataclass
class IngestionConfig:
    """Configuration for the ingestion process."""
    github_pat: Optional[str] = None
    ollama_base_url: str = "http://localhost:11434"
    ollama_embed_model: str = "nomic-embed-text"
    vector_store_backend: str = "faiss"
    milvus_host: str = "localhost"
    milvus_port: str = "19530"
    collection_name_strategy: str = "repo_name"
    tracking_collection: str = "repo_ingest_tracking"
    chunk_size: int = 1200
    chunk_overlap: int = 200
    supported_extensions: List[str] = None
    extensionless_files: List[str] = None
    
    def __post_init__(self):
        if self.supported_extensions is None:
            self.supported_extensions = [".tf", ".yml", ".yaml", ".tpl", ".md", ".py", 
                                       ".txt", ".jsx", ".tsx", ".js", ".ts"]
        if self.extensionless_files is None:
            self.extensionless_files = ["README", "LICENSE", "CHANGELOG", "CONTRIBUTING", "INSTALL"]


class ConfigManager:
    """Manages configuration and dynamic imports."""
    
    def __init__(self):
        self._dotenv_available = self._check_dotenv_availability()
        self._vector_store_imports = {}
        
    def _check_dotenv_availability(self) -> bool:
        """Check if python-dotenv is available."""
        try:
            from dotenv import load_dotenv
            return True
        except ImportError:
            return False
    
    def load_dotenv_if_available(self) -> bool:
        """Load .env file if dotenv is available."""
        if self._dotenv_available:
            try:
                from dotenv import load_dotenv
                load_dotenv()
                return True
            except Exception as e:
                print(f"Error loading .env file: {e}")
                return False
        return False
    
    def load_environment_config(self) -> IngestionConfig:
        """Load configuration from environment variables."""
        try:
            config = IngestionConfig(
                github_pat=os.environ["GITHUB_PAT"],
                ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
                ollama_embed_model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
                vector_store_backend=os.getenv("VECTOR_STORE_BACKEND", "faiss"),
                milvus_host=os.getenv("MILVUS_HOST", "localhost"),
                milvus_port=os.getenv("MILVUS_PORT", "19530"),
                collection_name_strategy=os.getenv("COLLECTION_NAME_STRATEGY", "repo_name"),
                tracking_collection=os.getenv("TRACKING_COLLECTION", "repo_ingest_tracking"),
            )
            return config
        except KeyError as e:
            raise ValueError(f"Required environment variable {e} is not set.")
    
    def load_vector_store_imports(self, backend: str):
        """Dynamically load vector store imports based on backend."""
        if backend == "milvus" and "milvus" not in self._vector_store_imports:
            try:
                from llama_index.vector_stores.milvus import MilvusVectorStore
                from pymilvus import Collection, CollectionSchema, DataType, FieldSchema, connections, utility
                
                self._vector_store_imports["milvus"] = {
                    "MilvusVectorStore": MilvusVectorStore,
                    "Collection": Collection,
                    "CollectionSchema": CollectionSchema,
                    "DataType": DataType,
                    "FieldSchema": FieldSchema,
                    "connections": connections,
                    "utility": utility
                }
            except ImportError as e:
                raise ImportError(f"Failed to import Milvus dependencies: {e}")
                
        elif backend == "faiss" and "faiss" not in self._vector_store_imports:
            try:
                from llama_index.vector_stores.faiss import FaissVectorStore
                import faiss
                
                self._vector_store_imports["faiss"] = {
                    "FaissVectorStore": FaissVectorStore,
                    "faiss": faiss
                }
            except ImportError as e:
                raise ImportError(f"Failed to import FAISS dependencies: {e}")
    
    def get_vector_store_imports(self, backend: str) -> Dict[str, Any]:
        """Get vector store imports for the specified backend."""
        if backend not in self._vector_store_imports:
            self.load_vector_store_imports(backend)
        return self._vector_store_imports[backend]


class VectorStoreManager:
    """Abstract base class for vector store operations."""
    
    def __init__(self, config: IngestionConfig, config_manager: ConfigManager):
        self.config = config
        self.config_manager = config_manager
        self._imports = config_manager.get_vector_store_imports(config.vector_store_backend)
    
    def create_vector_store(self, collection_name: str):
        """Create a vector store instance."""
        if self.config.vector_store_backend == "milvus":
            return self._create_milvus_store(collection_name)
        elif self.config.vector_store_backend == "faiss":
            return self._create_faiss_store(collection_name)
        else:
            raise ValueError(f"Unsupported vector store backend: {self.config.vector_store_backend}")
    
    def _create_milvus_store(self, collection_name: str):
        """Create Milvus vector store."""
        MilvusVectorStore = self._imports["MilvusVectorStore"]
        return MilvusVectorStore(
            host=self.config.milvus_host,
            port=self.config.milvus_port,
            collection_name=collection_name,
            overwrite=True,
        )
    
    def _create_faiss_store(self, collection_name: str):
        """Create FAISS vector store."""
        FaissVectorStore = self._imports["FaissVectorStore"]
        faiss = self._imports["faiss"]
        
        # Create FAISS index directory
        faiss_dir = Path("./faiss-data") / collection_name
        faiss_dir.mkdir(parents=True, exist_ok=True)
        
        # Create FAISS index
        d = 768  # Default dimension for nomic-embed-text model
        faiss_index = faiss.IndexFlatL2(d)
        
        return FaissVectorStore(faiss_index=faiss_index)


class IngestTracker:
    """Tracks ingested repositories and commits."""
    
    def __init__(self, config: IngestionConfig, config_manager: ConfigManager):
        self.config = config
        self.config_manager = config_manager
        if config.vector_store_backend == "milvus":
            self._imports = config_manager.get_vector_store_imports("milvus")
    
    def ensure_tracking_collection(self):
        """Ensure tracking collection/file exists."""
        if self.config.vector_store_backend == "milvus":
            return self._ensure_milvus_tracking()
        else:
            return self._ensure_faiss_tracking()
    
    def _ensure_milvus_tracking(self):
        """Ensure Milvus tracking collection exists."""
        utility = self._imports["utility"]
        Collection = self._imports["Collection"]
        CollectionSchema = self._imports["CollectionSchema"]
        FieldSchema = self._imports["FieldSchema"]
        DataType = self._imports["DataType"]
        
        if not utility.has_collection(self.config.tracking_collection):
            fields = [
                FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
                FieldSchema(name="payload", dtype=DataType.JSON),
            ]
            schema = CollectionSchema(fields, description="Tracks repo + commit ingests")
            Collection(name=self.config.tracking_collection, schema=schema)
        
        collection = Collection(self.config.tracking_collection)
        collection.load()
        return collection
    
    def _ensure_faiss_tracking(self):
        """Ensure FAISS tracking file exists."""
        tracking_file = Path("./faiss-data") / f"{self.config.tracking_collection}.json"
        tracking_file.parent.mkdir(parents=True, exist_ok=True)
        if not tracking_file.exists():
            tracking_file.write_text("[]")
        return tracking_file
    
    def mark_ingested(self, repo_name: str, collection: str, commit_sha: str):
        """Mark a repository as ingested."""
        if self.config.vector_store_backend == "milvus":
            self._mark_ingested_milvus(repo_name, collection, commit_sha)
        else:
            self._mark_ingested_faiss(repo_name, collection, commit_sha)
    
    def _mark_ingested_milvus(self, repo_name: str, collection: str, commit_sha: str):
        """Mark as ingested in Milvus."""
        collection_obj = self.ensure_tracking_collection()
        payload = {"repo": repo_name, "collection": collection, "commit_sha": commit_sha}
        collection_obj.insert([[payload]])
    
    def _mark_ingested_faiss(self, repo_name: str, collection: str, commit_sha: str):
        """Mark as ingested in FAISS tracking file."""
        tracking_file = self.ensure_tracking_collection()
        try:
            data = json.loads(tracking_file.read_text())
        except (json.JSONDecodeError, FileNotFoundError):
            data = []
        
        payload = {"repo": repo_name, "collection": collection, "commit_sha": commit_sha}
        data.append(payload)
        tracking_file.write_text(json.dumps(data, indent=2))
    
    def already_ingested(self, repo_name: str, collection: str, commit_sha: str) -> bool:
        """Check if repository has already been ingested."""
        if self.config.vector_store_backend == "milvus":
            return self._already_ingested_milvus(repo_name, collection, commit_sha)
        else:
            return self._already_ingested_faiss(repo_name, collection, commit_sha)
    
    def _already_ingested_milvus(self, repo_name: str, collection: str, commit_sha: str) -> bool:
        """Check if already ingested in Milvus."""
        collection_obj = self.ensure_tracking_collection()
        expr = (
            f'payload.repo == "{repo_name}" && '
            f'payload.commit_sha == "{commit_sha}" && '
            f'payload.collection == "{collection}"'
        )
        results = collection_obj.query(expr=expr, output_fields=["payload"], limit=1)
        return len(results) > 0
    
    def _already_ingested_faiss(self, repo_name: str, collection: str, commit_sha: str) -> bool:
        """Check if already ingested in FAISS."""
        tracking_file = self.ensure_tracking_collection()
        try:
            data = json.loads(tracking_file.read_text())
        except (json.JSONDecodeError, FileNotFoundError):
            return False
        
        for entry in data:
            if (entry.get("repo") == repo_name and
                entry.get("collection") == collection and
                entry.get("commit_sha") == commit_sha):
                return True
        return False


class RepositoryCloner:
    """Handles Git repository cloning operations."""
    
    def __init__(self, config: IngestionConfig):
        self.config = config
    
    def clone_repository(self, repo_https: str, dest: Path) -> str:
        """Clone a repository and return the commit SHA."""
        print(f"Starting clone operation for: {repo_https}")
        print(f"Destination directory: {dest}")
        
        if dest.exists():
            print(f"Removing existing directory: {dest}")
            shutil.rmtree(dest)
        
        try:
            # Create authenticated URL if PAT is available
            if self.config.github_pat:
                safe = repo_https.replace("https://", f"https://{self.config.github_pat}@")
                print("Using authenticated clone (PAT configured)")
            else:
                safe = repo_https
                print("Using public clone (no PAT)")
                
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


class DocumentProcessor:
    """Handles document loading, filtering, and processing."""
    
    def __init__(self, config: IngestionConfig):
        self.config = config
    
    def load_and_filter_documents(self, workdir: Path):
        """Load and filter documents from the working directory."""
        print(f"Scanning directory for indexable files: {workdir}")
        
        # Analyze repository contents
        self._analyze_repository_contents(workdir)
        
        # Load and filter documents
        return self._load_documents_with_filtering(workdir)
    
    def _analyze_repository_contents(self, workdir: Path):
        """Analyze repository contents and print statistics."""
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
        print(f"Required extensions: {self.config.supported_extensions}")
        print(f"Accepted extensionless files: {self.config.extensionless_files}")
    
    def _create_file_filter(self):
        """Create a file filter function."""
        def file_filter(file_path):
            path = Path(file_path)
            # Accept files with required extensions
            if path.suffix.lower() in self.config.supported_extensions:
                return True
            # Accept common extensionless files
            if path.name.upper() in self.config.extensionless_files:
                return True
            return False
        return file_filter
    
    def _load_documents_with_filtering(self, workdir: Path):
        """Load documents with filtering applied."""
        file_filter = self._create_file_filter()
        
        try:
            # Load all documents first
            temp_reader = SimpleDirectoryReader(
                input_dir=str(workdir),
                recursive=True,
                exclude_hidden=True,
            )
            temp_docs = temp_reader.load_data()
            
            # Filter documents based on criteria
            filtered_docs = []
            for doc in temp_docs:
                if file_filter(doc.metadata.get('file_path', '')):
                    filtered_docs.append(doc)
            
            if len(filtered_docs) == 0:
                print(f"\033[91m🚨 ERROR: No supported files found after filtering! 📁❌\033[0m")
                print(f"\033[91m   Directory: {workdir}\033[0m")
                print(f"\033[91m   Required extensions: {self.config.supported_extensions}\033[0m")
                print(f"\033[91m   Extensionless files: {self.config.extensionless_files}\033[0m")
                return None
                
            print(f"Documents loaded after filtering: {len(filtered_docs)}")
            return filtered_docs
            
        except ValueError as e:
            if "No files found" in str(e):
                print(f"\033[91m🚨 ERROR: SimpleDirectoryReader found no valid files! 📁❌\033[0m")
                print(f"\033[91m   Directory: {workdir}\033[0m")
                print(f"\033[91m   This usually means the repository has no supported file types.\033[0m")
            else:
                print(f"\033[91m🚨 ERROR: Unexpected file loading error! ⚠️\033[0m")
                print(f"\033[91m   {str(e)}\033[0m")
            return None
            
        except Exception as e:
            print(f"\033[91m🚨 ERROR: Failed to load documents! 💥\033[0m")
            print(f"\033[91m   Error type: {type(e).__name__}\033[0m")
            print(f"\033[91m   Error message: {str(e)}\033[0m")
            return None
    
    def add_metadata_to_documents(self, documents, repo_name: str, commit_sha: str):
        """Add global metadata to all documents."""
        for doc in documents:
            doc.metadata["commit_sha"] = commit_sha
            doc.metadata["repo"] = repo_name
        return documents


class IngestionOrchestrator:
    """Orchestrates the complete ingestion process."""
    
    def __init__(self, config: IngestionConfig, config_manager: ConfigManager):
        self.config = config
        self.config_manager = config_manager
        self.vector_store_manager = VectorStoreManager(config, config_manager)
        self.tracker = IngestTracker(config, config_manager)
        self.cloner = RepositoryCloner(config)
        self.processor = DocumentProcessor(config)
    
    def setup_embeddings(self):
        """Setup LlamaIndex embeddings."""
        Settings.embed_model = OllamaEmbedding(
            model_name=self.config.ollama_embed_model,
            base_url=self.config.ollama_base_url,
        )
    
    def get_collection_name(self, repo_name: str) -> str:
        """Get collection name for repository."""
        if self.config.collection_name_strategy == "repo_name":
            return repo_name.replace("/", "_")
        return self.config.collection_name_strategy
    
    def ingest_repository(self, repo_name: str, repo_https: str, collection_name: str):
        """Ingest a single repository."""
        workdir = Path("./work") / repo_name.replace("/", "__")
        
        try:
            # Clone repository
            commit_sha = self.cloner.clone_repository(repo_https, workdir)
            
            # Check if already ingested
            if self.tracker.already_ingested(repo_name, collection_name, commit_sha):
                print(f"Skip repo={repo_name} collection={collection_name} commit={commit_sha} (already ingested)")
                return
            
            # Setup embeddings
            self.setup_embeddings()
            
            # Process documents
            documents = self.processor.load_and_filter_documents(workdir)
            if documents is None:
                return
            
            # Add metadata
            documents = self.processor.add_metadata_to_documents(documents, repo_name, commit_sha)
            
            # Create vector store and index
            self._create_vector_index(documents, collection_name, repo_name, commit_sha)
            
        except Exception as e:
            print(f"\033[91m🚨 ERROR: Failed to ingest repository {repo_name}! 💥\033[0m")
            print(f"\033[91m   Error type: {type(e).__name__}\033[0m")
            print(f"\033[91m   Error message: {str(e)}\033[0m")
            raise
    
    def _create_vector_index(self, documents, collection_name: str, repo_name: str, commit_sha: str):
        """Create vector index from documents."""
        try:
            # Create text splitter
            splitter = SentenceSplitter(
                chunk_size=self.config.chunk_size, 
                chunk_overlap=self.config.chunk_overlap
            )
            
            # Create vector store
            vector_store = self.vector_store_manager.create_vector_store(collection_name)
            storage_context = StorageContext.from_defaults(vector_store=vector_store)
            
            # Create index
            index = VectorStoreIndex.from_documents(
                documents,
                storage_context=storage_context,
                transformations=[splitter],
                show_progress=True,
            )
            
            print(f"Ingested repo={repo_name} collection={collection_name} commit={commit_sha} nodes={len(index.docstore.docs)}")
            self.tracker.mark_ingested(repo_name, collection_name, commit_sha)
            
        except ConnectionError as e:
            if "Ollama" in str(e):
                print(f"\033[91m🚨 ERROR: Cannot connect to Ollama! 🦙❌\033[0m")
                print(f"\033[91m   Ollama service is not running on {self.config.ollama_base_url}\033[0m")
                print(f"\033[91m   Please start Ollama service or check configuration.\033[0m")
                print(f"\033[91m   Error: {str(e)}\033[0m")
            else:
                print(f"\033[91m🚨 ERROR: Connection error! 🌐❌\033[0m")
                print(f"\033[91m   Error: {str(e)}\033[0m")
            raise
            
        except Exception as e:
            print(f"\033[91m🚨 ERROR: Failed to create vector index! 🗂️💥\033[0m")
            print(f"\033[91m   Repository: {repo_name}\033[0m")
            print(f"\033[91m   Collection: {collection_name}\033[0m")
            print(f"\033[91m   Backend: {self.config.vector_store_backend}\033[0m")
            print(f"\033[91m   Error type: {type(e).__name__}\033[0m")
            print(f"\033[91m   Error message: {str(e)}\033[0m")
            raise


class CLIInterface:
    """Command-line interface for the ingestion system."""
    
    def __init__(self):
        self.config_manager = ConfigManager()
    
    def parse_arguments(self) -> argparse.Namespace:
        """Parse command-line arguments."""
        parser = argparse.ArgumentParser(description="Ingest GitHub repositories into vector store")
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
        
        return parser.parse_args()
    
    def parse_repository_specs(self, specs: str) -> List[Tuple[str, str, str]]:
        """Parse repository specifications."""
        repos: List[Tuple[str, str, str]] = []
        for entry in specs.split():
            normalized = entry.strip()
            if not normalized:
                continue
            if normalized.startswith("https://"):
                repo_https = normalized
                if repo_https.endswith(".git"):
                    repo_name = repo_https[len("https://github.com/"):-4]
                else:
                    repo_name = repo_https[len("https://github.com/"):]
                    repo_https = f"{repo_https}.git"
            else:
                repo_name = normalized
                repo_https = f"https://github.com/{repo_name}.git"
            
            # Generate collection name
            collection_name = repo_name.replace("/", "_")
            repos.append((repo_name, repo_https, collection_name))
        
        return repos
    
    def collect_repository_specs(self, args: argparse.Namespace) -> List[Tuple[str, str, str]]:
        """Collect repository specifications from various sources."""
        repo_spec_env = os.getenv("GITHUB_REPOS", "").strip()
        repo_spec_sources: List[str] = []
        
        if repo_spec_env:
            repo_spec_sources.append(repo_spec_env)
        if args.repo_names:
            repo_spec_sources.append(args.repo_names)
        repo_spec_sources.extend(args.repo_name)
        
        repos: List[Tuple[str, str, str]] = []
        for chunk in repo_spec_sources:
            repos.extend(self.parse_repository_specs(chunk))
        
        if not repos:
            raise ValueError("Provide at least one repo via --repo-name, --repo-names, or GITHUB_REPOS env var")
        
        return repos
    
    def run(self):
        """Main entry point for CLI."""
        args = self.parse_arguments()
        
        # Handle dotenv loading
        if args.use_dotenv:
            if not self.config_manager.load_dotenv_if_available():
                print("Error: python-dotenv is not installed. Install it with: pip install python-dotenv")
                exit(1)
            print("Loaded environment variables from .env file")
        
        # Load configuration
        try:
            config = self.config_manager.load_environment_config()
            print(f"Environment variables loaded successfully. GITHUB_PAT: {'*' * len(config.github_pat) if config.github_pat else 'Not set'}")
            print(f"OLLAMA_BASE_URL: {config.ollama_base_url}")
            print(f"VECTOR_STORE_BACKEND: {config.vector_store_backend}")
            
            # Load vector store imports
            self.config_manager.load_vector_store_imports(config.vector_store_backend)
            print(f"Vector store imports loaded for backend: {config.vector_store_backend}")
            
        except ValueError as e:
            print(f"Error: {e}")
            print("Make sure to set GITHUB_PAT environment variable or use --dot-env flag with .env file.")
            exit(1)
        except ImportError as e:
            print(f"Error: {e}")
            exit(1)
        
        # Collect repository specifications
        try:
            repos = self.collect_repository_specs(args)
        except ValueError as e:
            print(f"Error: {e}")
            exit(1)
        
        # Create orchestrator and process repositories
        orchestrator = IngestionOrchestrator(config, self.config_manager)
        
        for repo_name, repo_https, collection in repos:
            # Ensure work directory exists
            workdir = Path("./work") / repo_name.replace("/", "__")
            workdir.mkdir(parents=True, exist_ok=True)
            
            try:
                orchestrator.ingest_repository(repo_name, repo_https, collection)
            except Exception as e:
                print(f"Failed to ingest {repo_name}: {e}")
                continue


def main():
    """Main entry point."""
    cli = CLIInterface()
    cli.run()


if __name__ == "__main__":
    main()