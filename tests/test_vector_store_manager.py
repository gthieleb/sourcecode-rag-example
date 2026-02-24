"""
Tests for VectorStoreManager class.
"""
import pytest
from unittest.mock import Mock, patch

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ingestion_refactored import VectorStoreManager, IngestionConfig, ConfigManager


class TestVectorStoreManager:
    """Test cases for VectorStoreManager."""
    
    def test_init(self, sample_config, mock_config_manager):
        """Test VectorStoreManager initialization."""
        manager = VectorStoreManager(sample_config, mock_config_manager)
        
        assert manager.config == sample_config
        assert manager.config_manager == mock_config_manager
        assert hasattr(manager, '_imports')
    
    def test_create_vector_store_faiss(self, sample_config, mock_config_manager):
        """Test creating FAISS vector store."""
        sample_config.vector_store_backend = "faiss"
        manager = VectorStoreManager(sample_config, mock_config_manager)
        
        with patch.object(manager, '_create_faiss_store') as mock_create_faiss:
            mock_store = Mock()
            mock_create_faiss.return_value = mock_store
            
            result = manager.create_vector_store("test_collection")
            
            mock_create_faiss.assert_called_once_with("test_collection")
            assert result == mock_store
    
    def test_create_vector_store_milvus(self, sample_config, mock_config_manager):
        """Test creating Milvus vector store."""
        sample_config.vector_store_backend = "milvus"
        manager = VectorStoreManager(sample_config, mock_config_manager)
        
        with patch.object(manager, '_create_milvus_store') as mock_create_milvus:
            mock_store = Mock()
            mock_create_milvus.return_value = mock_store
            
            result = manager.create_vector_store("test_collection")
            
            mock_create_milvus.assert_called_once_with("test_collection")
            assert result == mock_store
    
    def test_create_vector_store_unsupported_backend(self, sample_config, mock_config_manager):
        """Test creating vector store with unsupported backend."""
        sample_config.vector_store_backend = "unsupported"
        manager = VectorStoreManager(sample_config, mock_config_manager)
        
        with pytest.raises(ValueError, match="Unsupported vector store backend: unsupported"):
            manager.create_vector_store("test_collection")
    
    def test_create_milvus_store(self, sample_config, mock_config_manager):
        """Test creating Milvus vector store implementation."""
        sample_config.vector_store_backend = "milvus"
        sample_config.milvus_host = "test-host"
        sample_config.milvus_port = "19530"
        
        mock_milvus_store_class = Mock()
        mock_config_manager._vector_store_imports = {
            "milvus": {"MilvusVectorStore": mock_milvus_store_class}
        }
        
        manager = VectorStoreManager(sample_config, mock_config_manager)
        result = manager._create_milvus_store("test_collection")
        
        mock_milvus_store_class.assert_called_once_with(
            host="test-host",
            port="19530",
            collection_name="test_collection",
            overwrite=True
        )
        assert result == mock_milvus_store_class.return_value
    
    @patch('pathlib.Path.mkdir')
    def test_create_faiss_store(self, mock_mkdir, sample_config, mock_config_manager, temp_directory):
        """Test creating FAISS vector store implementation."""
        sample_config.vector_store_backend = "faiss"
        
        mock_faiss_store_class = Mock()
        mock_faiss_module = Mock()
        mock_faiss_index = Mock()
        mock_faiss_module.IndexFlatL2.return_value = mock_faiss_index
        
        mock_config_manager._vector_store_imports = {
            "faiss": {
                "FaissVectorStore": mock_faiss_store_class,
                "faiss": mock_faiss_module
            }
        }
        
        manager = VectorStoreManager(sample_config, mock_config_manager)
        
        with patch('pathlib.Path.mkdir'):
            result = manager._create_faiss_store("test_collection")
        
        mock_faiss_module.IndexFlatL2.assert_called_once_with(768)
        mock_faiss_store_class.assert_called_once_with(faiss_index=mock_faiss_index)
        assert result == mock_faiss_store_class.return_value
    
    def test_imports_loading_on_init(self, sample_config):
        """Test that imports are loaded during initialization."""
        mock_config_manager = Mock()
        mock_imports = {"test": "imports"}
        mock_config_manager.get_vector_store_imports.return_value = mock_imports
        
        manager = VectorStoreManager(sample_config, mock_config_manager)
        
        mock_config_manager.get_vector_store_imports.assert_called_once_with(
            sample_config.vector_store_backend
        )
        assert manager._imports == mock_imports