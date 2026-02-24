"""
Pytest configuration and shared fixtures for ingestion tests.
"""
import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, MagicMock, patch
from typing import Dict, Any
import sys

# Mock all llama_index and related dependencies before any imports
sys.modules['llama_index.core'] = Mock()
sys.modules['llama_index.core.node_parser'] = Mock()
sys.modules['llama_index.core.text_splitter'] = Mock()
sys.modules['llama_index.embeddings.ollama'] = Mock()
sys.modules['llama_index.vector_stores.milvus'] = Mock()
sys.modules['llama_index.vector_stores.faiss'] = Mock()
sys.modules['pymilvus'] = Mock()
sys.modules['faiss'] = Mock()

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Import our modules after mocking dependencies
from ingestion_refactored import (
    IngestionConfig,
    ConfigManager,
    VectorStoreManager,
    IngestTracker,
    RepositoryCloner,
    DocumentProcessor,
    IngestionOrchestrator,
    CLIInterface
)


@pytest.fixture
def sample_config():
    """Sample ingestion configuration for testing."""
    return IngestionConfig(
        github_pat="test_token",
        ollama_base_url="http://test:11434",
        ollama_embed_model="test-embed",
        vector_store_backend="faiss",
        milvus_host="test-host",
        milvus_port="19530",
        collection_name_strategy="repo_name",
        tracking_collection="test_tracking",
        chunk_size=500,
        chunk_overlap=100,
        supported_extensions=[".py", ".md", ".txt"],
        extensionless_files=["README", "LICENSE"]
    )


@pytest.fixture
def mock_config_manager():
    """Mock ConfigManager for testing."""
    manager = Mock(spec=ConfigManager)
    manager._dotenv_available = True
    manager._vector_store_imports = {
        "faiss": {
            "FaissVectorStore": Mock(),
            "faiss": Mock()
        },
        "milvus": {
            "MilvusVectorStore": Mock(),
            "Collection": Mock(),
            "CollectionSchema": Mock(),
            "DataType": Mock(),
            "FieldSchema": Mock(),
            "connections": Mock(),
            "utility": Mock()
        }
    }
    return manager


@pytest.fixture
def temp_directory():
    """Temporary directory for testing file operations."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)


@pytest.fixture
def mock_git_repo():
    """Mock Git repository for testing."""
    repo_mock = Mock()
    repo_mock.head.commit.hexsha = "abc123def456"
    return repo_mock


@pytest.fixture
def sample_repository_content(temp_directory):
    """Create sample repository content for testing."""
    repo_dir = temp_directory / "test_repo"
    repo_dir.mkdir()
    
    # Create various file types
    (repo_dir / "main.py").write_text("print('Hello World')")
    (repo_dir / "README.md").write_text("# Test Repository")
    (repo_dir / "config.yml").write_text("key: value")
    (repo_dir / "script.js").write_text("console.log('test');")
    (repo_dir / "LICENSE").write_text("MIT License")
    (repo_dir / "ignored.log").write_text("log content")  # Should be filtered out
    
    # Create subdirectory
    sub_dir = repo_dir / "subdir"
    sub_dir.mkdir()
    (sub_dir / "module.py").write_text("def test(): pass")
    
    return repo_dir


@pytest.fixture
def mock_llama_index_components():
    """Mock LlamaIndex components for testing."""
    with patch.multiple(
        'ingestion_refactored',
        Settings=Mock(),
        SimpleDirectoryReader=Mock(),
        VectorStoreIndex=Mock(),
        StorageContext=Mock(),
        SentenceSplitter=Mock(),
        OllamaEmbedding=Mock()
    ) as mocks:
        # Configure SimpleDirectoryReader mock
        mock_reader = Mock()
        mock_doc = Mock()
        mock_doc.metadata = {'file_path': 'test.py'}
        mock_reader.load_data.return_value = [mock_doc]
        mocks['SimpleDirectoryReader'].return_value = mock_reader
        
        # Configure VectorStoreIndex mock
        mock_index = Mock()
        mock_index.docstore.docs = {'doc1': 'content1', 'doc2': 'content2'}
        mocks['VectorStoreIndex'].from_documents.return_value = mock_index
        
        yield mocks


@pytest.fixture
def mock_environment_variables():
    """Mock environment variables for testing."""
    env_vars = {
        'GITHUB_PAT': 'test_token',
        'OLLAMA_BASE_URL': 'http://test:11434',
        'OLLAMA_EMBED_MODEL': 'test-embed',
        'VECTOR_STORE_BACKEND': 'faiss',
        'MILVUS_HOST': 'test-host',
        'MILVUS_PORT': '19530',
        'COLLECTION_NAME_STRATEGY': 'repo_name',
        'TRACKING_COLLECTION': 'test_tracking'
    }
    
    with patch.dict('os.environ', env_vars):
        yield env_vars


@pytest.fixture
def vector_store_manager(sample_config, mock_config_manager):
    """Vector store manager instance for testing."""
    return VectorStoreManager(sample_config, mock_config_manager)


@pytest.fixture
def ingest_tracker(sample_config, mock_config_manager):
    """Ingest tracker instance for testing."""
    return IngestTracker(sample_config, mock_config_manager)


@pytest.fixture
def repository_cloner(sample_config):
    """Repository cloner instance for testing."""
    return RepositoryCloner(sample_config)


@pytest.fixture
def document_processor(sample_config):
    """Document processor instance for testing."""
    return DocumentProcessor(sample_config)


@pytest.fixture
def ingestion_orchestrator(sample_config, mock_config_manager):
    """Ingestion orchestrator instance for testing."""
    return IngestionOrchestrator(sample_config, mock_config_manager)


@pytest.fixture
def cli_interface():
    """CLI interface instance for testing."""
    return CLIInterface()


@pytest.fixture(autouse=True)
def clean_work_directory():
    """Clean up work directory before and after tests."""
    work_dir = Path("./work")
    faiss_dir = Path("./faiss-data")
    
    # Clean up before test
    if work_dir.exists():
        shutil.rmtree(work_dir)
    if faiss_dir.exists():
        shutil.rmtree(faiss_dir)
    
    yield
    
    # Clean up after test
    if work_dir.exists():
        shutil.rmtree(work_dir)
    if faiss_dir.exists():
        shutil.rmtree(faiss_dir)


@pytest.fixture
def mock_successful_clone():
    """Mock successful git clone operation."""
    with patch('ingestion_refactored.Repo') as mock_repo_class:
        mock_repo = Mock()
        mock_repo.head.commit.hexsha = "test_commit_sha"
        mock_repo_class.clone_from.return_value = mock_repo
        yield mock_repo


# Test markers for different test categories
def pytest_configure(config):
    """Configure pytest markers."""
    config.addinivalue_line(
        "markers", "unit: Unit tests"
    )
    config.addinivalue_line(
        "markers", "integration: Integration tests"  
    )
    config.addinivalue_line(
        "markers", "slow: Slow running tests"
    )
    config.addinivalue_line(
        "markers", "requires_ollama: Tests that require Ollama service"
    )
    config.addinivalue_line(
        "markers", "requires_milvus: Tests that require Milvus service"
    )