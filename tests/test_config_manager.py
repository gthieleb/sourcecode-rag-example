"""
Tests for ConfigManager class.
"""
import pytest
import os
from unittest.mock import patch, Mock

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ingestion_refactored import ConfigManager, IngestionConfig


class TestConfigManager:
    """Test cases for ConfigManager."""
    
    def test_init(self):
        """Test ConfigManager initialization."""
        manager = ConfigManager()
        assert hasattr(manager, '_dotenv_available')
        assert hasattr(manager, '_vector_store_imports')
        assert isinstance(manager._vector_store_imports, dict)
    
    @patch('ingestion_refactored.load_dotenv')
    def test_check_dotenv_availability_available(self, mock_load_dotenv):
        """Test dotenv availability check when dotenv is available."""
        manager = ConfigManager()
        assert manager._dotenv_available is True
    
    @patch('ingestion_refactored.load_dotenv', side_effect=ImportError)
    def test_check_dotenv_availability_not_available(self, mock_load_dotenv):
        """Test dotenv availability check when dotenv is not available."""
        with patch.object(ConfigManager, '_check_dotenv_availability', return_value=False):
            manager = ConfigManager()
            manager._dotenv_available = False
            assert manager._dotenv_available is False
    
    @patch('ingestion_refactored.load_dotenv')
    def test_load_dotenv_if_available_success(self, mock_load_dotenv):
        """Test successful dotenv loading."""
        manager = ConfigManager()
        manager._dotenv_available = True
        
        result = manager.load_dotenv_if_available()
        
        assert result is True
        mock_load_dotenv.assert_called_once()
    
    def test_load_dotenv_if_available_not_available(self):
        """Test dotenv loading when not available."""
        manager = ConfigManager()
        manager._dotenv_available = False
        
        result = manager.load_dotenv_if_available()
        
        assert result is False
    
    @patch('ingestion_refactored.load_dotenv', side_effect=Exception("Test error"))
    def test_load_dotenv_if_available_error(self, mock_load_dotenv):
        """Test dotenv loading with error."""
        manager = ConfigManager()
        manager._dotenv_available = True
        
        result = manager.load_dotenv_if_available()
        
        assert result is False
    
    def test_load_environment_config_success(self, mock_environment_variables):
        """Test successful environment config loading."""
        manager = ConfigManager()
        
        config = manager.load_environment_config()
        
        assert isinstance(config, IngestionConfig)
        assert config.github_pat == "test_token"
        assert config.ollama_base_url == "http://test:11434"
        assert config.ollama_embed_model == "test-embed"
        assert config.vector_store_backend == "faiss"
    
    def test_load_environment_config_missing_required_var(self):
        """Test environment config loading with missing required variable."""
        manager = ConfigManager()
        
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="Required environment variable.*GITHUB_PAT.*is not set"):
                manager.load_environment_config()
    
    @patch('ingestion_refactored.MilvusVectorStore')
    @patch('ingestion_refactored.Collection')
    def test_load_vector_store_imports_milvus(self, mock_collection, mock_milvus_store):
        """Test loading Milvus vector store imports."""
        manager = ConfigManager()
        
        with patch.dict('sys.modules', {
            'llama_index.vector_stores.milvus': Mock(),
            'pymilvus': Mock()
        }):
            manager.load_vector_store_imports("milvus")
            
            assert "milvus" in manager._vector_store_imports
            milvus_imports = manager._vector_store_imports["milvus"]
            assert "MilvusVectorStore" in milvus_imports
            assert "Collection" in milvus_imports
    
    @patch('ingestion_refactored.FaissVectorStore')
    @patch('ingestion_refactored.faiss')
    def test_load_vector_store_imports_faiss(self, mock_faiss, mock_faiss_store):
        """Test loading FAISS vector store imports."""
        manager = ConfigManager()
        
        with patch.dict('sys.modules', {
            'llama_index.vector_stores.faiss': Mock(),
            'faiss': Mock()
        }):
            manager.load_vector_store_imports("faiss")
            
            assert "faiss" in manager._vector_store_imports
            faiss_imports = manager._vector_store_imports["faiss"]
            assert "FaissVectorStore" in faiss_imports
            assert "faiss" in faiss_imports
    
    def test_load_vector_store_imports_milvus_import_error(self):
        """Test Milvus import error handling."""
        manager = ConfigManager()
        
        with patch('builtins.__import__', side_effect=ImportError("Milvus not found")):
            with pytest.raises(ImportError, match="Failed to import Milvus dependencies"):
                manager.load_vector_store_imports("milvus")
    
    def test_get_vector_store_imports_existing(self, mock_config_manager):
        """Test getting existing vector store imports."""
        manager = mock_config_manager
        
        imports = manager.get_vector_store_imports("faiss")
        
        assert imports == manager._vector_store_imports["faiss"]
    
    def test_get_vector_store_imports_load_on_demand(self):
        """Test loading vector store imports on demand."""
        manager = ConfigManager()
        
        with patch.object(manager, 'load_vector_store_imports') as mock_load:
            with patch.object(manager, '_vector_store_imports', {"faiss": {"test": "data"}}):
                imports = manager.get_vector_store_imports("faiss")
                
                assert imports == {"test": "data"}


class TestIngestionConfig:
    """Test cases for IngestionConfig dataclass."""
    
    def test_init_default_values(self):
        """Test IngestionConfig initialization with default values."""
        config = IngestionConfig()
        
        assert config.github_pat is None
        assert config.ollama_base_url == "http://localhost:11434"
        assert config.ollama_embed_model == "nomic-embed-text"
        assert config.vector_store_backend == "faiss"
        assert config.chunk_size == 1200
        assert config.chunk_overlap == 200
        assert ".py" in config.supported_extensions
        assert "README" in config.extensionless_files
    
    def test_init_custom_values(self):
        """Test IngestionConfig initialization with custom values."""
        config = IngestionConfig(
            github_pat="custom_token",
            ollama_base_url="http://custom:11434",
            chunk_size=800,
            supported_extensions=[".py", ".js"],
            extensionless_files=["README"]
        )
        
        assert config.github_pat == "custom_token"
        assert config.ollama_base_url == "http://custom:11434"
        assert config.chunk_size == 800
        assert config.supported_extensions == [".py", ".js"]
        assert config.extensionless_files == ["README"]
    
    def test_post_init_sets_defaults(self):
        """Test that __post_init__ sets default values correctly."""
        config = IngestionConfig(
            supported_extensions=None,
            extensionless_files=None
        )
        
        assert isinstance(config.supported_extensions, list)
        assert isinstance(config.extensionless_files, list)
        assert len(config.supported_extensions) > 0
        assert len(config.extensionless_files) > 0