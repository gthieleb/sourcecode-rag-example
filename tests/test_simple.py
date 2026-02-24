"""
Simple test validation to verify test structure.
"""
import pytest
from pathlib import Path
from unittest.mock import Mock, patch
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Mock llama_index imports before importing our module
with patch.dict('sys.modules', {
    'llama_index.core': Mock(),
    'llama_index.core.node_parser': Mock(),
    'llama_index.core.text_splitter': Mock(),
    'llama_index.embeddings.ollama': Mock(),
    'llama_index.vector_stores.milvus': Mock(),
    'llama_index.vector_stores.faiss': Mock(),
    'pymilvus': Mock(),
    'faiss': Mock()
}):
    from ingestion_refactored import IngestionConfig, ConfigManager


def test_ingestion_config_creation():
    """Test that IngestionConfig can be created with default values."""
    config = IngestionConfig()
    
    assert config.ollama_base_url == "http://localhost:11434"
    assert config.ollama_embed_model == "nomic-embed-text"
    assert config.vector_store_backend == "faiss"
    assert config.chunk_size == 1200
    assert config.chunk_overlap == 200
    assert ".py" in config.supported_extensions
    assert "README" in config.extensionless_files


def test_ingestion_config_custom_values():
    """Test IngestionConfig with custom values."""
    config = IngestionConfig(
        github_pat="custom_token",
        chunk_size=800,
        supported_extensions=[".py", ".js"]
    )
    
    assert config.github_pat == "custom_token"
    assert config.chunk_size == 800
    assert config.supported_extensions == [".py", ".js"]


def test_config_manager_creation():
    """Test that ConfigManager can be created."""
    manager = ConfigManager()
    
    assert hasattr(manager, '_dotenv_available')
    assert hasattr(manager, '_vector_store_imports')


@patch('os.environ', {'GITHUB_PAT': 'test_token'})
def test_config_manager_load_environment():
    """Test loading environment configuration."""
    manager = ConfigManager()
    
    config = manager.load_environment_config()
    
    assert config.github_pat == 'test_token'
    assert isinstance(config, IngestionConfig)


def test_config_manager_missing_env_var():
    """Test handling of missing environment variable."""
    manager = ConfigManager()
    
    with patch.dict('os.environ', {}, clear=True):
        with pytest.raises(ValueError, match="Required environment variable.*GITHUB_PAT.*is not set"):
            manager.load_environment_config()


if __name__ == "__main__":
    pytest.main([__file__ + "::test_ingestion_config_creation", "-v"])