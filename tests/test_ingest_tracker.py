"""
Tests for IngestTracker class.
"""
import pytest
import json
from pathlib import Path
from unittest.mock import Mock, patch, mock_open

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ingestion_refactored import IngestTracker, IngestionConfig, ConfigManager


class TestIngestTracker:
    """Test cases for IngestTracker."""
    
    def test_init(self, sample_config, mock_config_manager):
        """Test IngestTracker initialization."""
        tracker = IngestTracker(sample_config, mock_config_manager)
        
        assert tracker.config == sample_config
        assert tracker.config_manager == mock_config_manager
    
    def test_init_milvus_loads_imports(self, sample_config, mock_config_manager):
        """Test that Milvus imports are loaded on initialization for Milvus backend."""
        sample_config.vector_store_backend = "milvus"
        
        tracker = IngestTracker(sample_config, mock_config_manager)
        
        mock_config_manager.get_vector_store_imports.assert_called_once_with("milvus")
    
    def test_ensure_tracking_collection_faiss(self, sample_config, mock_config_manager, temp_directory):
        """Test ensuring FAISS tracking collection."""
        sample_config.vector_store_backend = "faiss"
        sample_config.tracking_collection = "test_tracking"
        
        tracker = IngestTracker(sample_config, mock_config_manager)
        
        with patch('pathlib.Path.mkdir') as mock_mkdir, \
             patch('pathlib.Path.exists', return_value=False), \
             patch('pathlib.Path.write_text') as mock_write:
            
            result = tracker.ensure_tracking_collection()
            
            mock_mkdir.assert_called_once_with(parents=True, exist_ok=True)
            mock_write.assert_called_once_with("[]")
            assert isinstance(result, type(Path()))
    
    def test_ensure_tracking_collection_faiss_existing(self, sample_config, mock_config_manager):
        """Test ensuring FAISS tracking collection when file exists."""
        sample_config.vector_store_backend = "faiss"
        tracker = IngestTracker(sample_config, mock_config_manager)
        
        with patch('pathlib.Path.mkdir'), \
             patch('pathlib.Path.exists', return_value=True):
            
            result = tracker.ensure_tracking_collection()
            assert isinstance(result, type(Path()))
    
    def test_ensure_tracking_collection_milvus(self, sample_config, mock_config_manager):
        """Test ensuring Milvus tracking collection."""
        sample_config.vector_store_backend = "milvus"
        sample_config.tracking_collection = "test_tracking"
        
        mock_utility = Mock()
        mock_collection_class = Mock()
        mock_collection_schema = Mock()
        mock_field_schema = Mock()
        mock_data_type = Mock()
        
        mock_config_manager._vector_store_imports = {
            "milvus": {
                "utility": mock_utility,
                "Collection": mock_collection_class,
                "CollectionSchema": mock_collection_schema,
                "FieldSchema": mock_field_schema,
                "DataType": mock_data_type
            }
        }
        
        mock_utility.has_collection.return_value = False
        mock_collection = Mock()
        mock_collection_class.return_value = mock_collection
        
        tracker = IngestTracker(sample_config, mock_config_manager)
        result = tracker._ensure_milvus_tracking()
        
        mock_utility.has_collection.assert_called_once_with("test_tracking")
        mock_collection.load.assert_called_once()
        assert result == mock_collection
    
    def test_mark_ingested_faiss(self, sample_config, mock_config_manager, temp_directory):
        """Test marking as ingested in FAISS."""
        sample_config.vector_store_backend = "faiss"
        tracker = IngestTracker(sample_config, mock_config_manager)
        
        test_data = [{"existing": "data"}]
        
        with patch.object(tracker, 'ensure_tracking_collection') as mock_ensure, \
             patch('json.loads', return_value=test_data) as mock_loads, \
             patch('pathlib.Path.read_text', return_value='[{"existing": "data"}]'), \
             patch('pathlib.Path.write_text') as mock_write, \
             patch('json.dumps', return_value='updated_json') as mock_dumps:
            
            mock_tracking_file = Mock()
            mock_ensure.return_value = mock_tracking_file
            
            tracker.mark_ingested("test/repo", "test_collection", "abc123")
            
            # Verify the payload was added
            expected_payload = {"repo": "test/repo", "collection": "test_collection", "commit_sha": "abc123"}
            mock_dumps.assert_called_once()
            args = mock_dumps.call_args[0][0]  # First argument to dumps
            assert expected_payload in args
            mock_write.assert_called_once_with('updated_json')
    
    def test_mark_ingested_milvus(self, sample_config, mock_config_manager):
        """Test marking as ingested in Milvus."""
        sample_config.vector_store_backend = "milvus"
        tracker = IngestTracker(sample_config, mock_config_manager)
        
        mock_collection = Mock()
        
        with patch.object(tracker, 'ensure_tracking_collection', return_value=mock_collection):
            tracker.mark_ingested("test/repo", "test_collection", "abc123")
            
            expected_payload = {"repo": "test/repo", "collection": "test_collection", "commit_sha": "abc123"}
            mock_collection.insert.assert_called_once_with([[expected_payload]])
    
    def test_already_ingested_faiss_true(self, sample_config, mock_config_manager):
        """Test checking if already ingested in FAISS - returns True."""
        sample_config.vector_store_backend = "faiss"
        tracker = IngestTracker(sample_config, mock_config_manager)
        
        test_data = [
            {"repo": "test/repo", "collection": "test_collection", "commit_sha": "abc123"},
            {"repo": "other/repo", "collection": "other_collection", "commit_sha": "def456"}
        ]
        
        with patch.object(tracker, 'ensure_tracking_collection') as mock_ensure, \
             patch('json.loads', return_value=test_data), \
             patch('pathlib.Path.read_text'):
            
            mock_tracking_file = Mock()
            mock_ensure.return_value = mock_tracking_file
            
            result = tracker.already_ingested("test/repo", "test_collection", "abc123")
            
            assert result is True
    
    def test_already_ingested_faiss_false(self, sample_config, mock_config_manager):
        """Test checking if already ingested in FAISS - returns False."""
        sample_config.vector_store_backend = "faiss"
        tracker = IngestTracker(sample_config, mock_config_manager)
        
        test_data = [
            {"repo": "other/repo", "collection": "other_collection", "commit_sha": "def456"}
        ]
        
        with patch.object(tracker, 'ensure_tracking_collection') as mock_ensure, \
             patch('json.loads', return_value=test_data), \
             patch('pathlib.Path.read_text'):
            
            mock_tracking_file = Mock()
            mock_ensure.return_value = mock_tracking_file
            
            result = tracker.already_ingested("test/repo", "test_collection", "abc123")
            
            assert result is False
    
    def test_already_ingested_faiss_file_error(self, sample_config, mock_config_manager):
        """Test checking if already ingested in FAISS with file error."""
        sample_config.vector_store_backend = "faiss"
        tracker = IngestTracker(sample_config, mock_config_manager)
        
        with patch.object(tracker, 'ensure_tracking_collection') as mock_ensure, \
             patch('json.loads', side_effect=json.JSONDecodeError("test", "doc", 0)):
            
            mock_tracking_file = Mock()
            mock_ensure.return_value = mock_tracking_file
            
            result = tracker.already_ingested("test/repo", "test_collection", "abc123")
            
            assert result is False
    
    def test_already_ingested_milvus_true(self, sample_config, mock_config_manager):
        """Test checking if already ingested in Milvus - returns True."""
        sample_config.vector_store_backend = "milvus"
        tracker = IngestTracker(sample_config, mock_config_manager)
        
        mock_collection = Mock()
        mock_collection.query.return_value = [{"payload": "data"}]  # Non-empty result
        
        with patch.object(tracker, 'ensure_tracking_collection', return_value=mock_collection):
            result = tracker.already_ingested("test/repo", "test_collection", "abc123")
            
            assert result is True
            expected_expr = (
                'payload.repo == "test/repo" && '
                'payload.commit_sha == "abc123" && '
                'payload.collection == "test_collection"'
            )
            mock_collection.query.assert_called_once_with(
                expr=expected_expr, output_fields=["payload"], limit=1
            )
    
    def test_already_ingested_milvus_false(self, sample_config, mock_config_manager):
        """Test checking if already ingested in Milvus - returns False."""
        sample_config.vector_store_backend = "milvus"
        tracker = IngestTracker(sample_config, mock_config_manager)
        
        mock_collection = Mock()
        mock_collection.query.return_value = []  # Empty result
        
        with patch.object(tracker, 'ensure_tracking_collection', return_value=mock_collection):
            result = tracker.already_ingested("test/repo", "test_collection", "abc123")
            
            assert result is False
    
    def test_mark_ingested_faiss_file_error(self, sample_config, mock_config_manager):
        """Test marking as ingested in FAISS with file read error."""
        sample_config.vector_store_backend = "faiss"
        tracker = IngestTracker(sample_config, mock_config_manager)
        
        with patch.object(tracker, 'ensure_tracking_collection') as mock_ensure, \
             patch('json.loads', side_effect=json.JSONDecodeError("test", "doc", 0)), \
             patch('pathlib.Path.write_text') as mock_write, \
             patch('json.dumps', return_value='[{"repo": "test/repo", "collection": "test_collection", "commit_sha": "abc123"}]'):
            
            mock_tracking_file = Mock()
            mock_ensure.return_value = mock_tracking_file
            
            tracker.mark_ingested("test/repo", "test_collection", "abc123")
            
            # Should handle the error and create new data
            mock_write.assert_called_once()
    
    def test_ensure_tracking_collection_dispatch_faiss(self, sample_config, mock_config_manager):
        """Test that ensure_tracking_collection dispatches to FAISS implementation."""
        sample_config.vector_store_backend = "faiss"
        tracker = IngestTracker(sample_config, mock_config_manager)
        
        with patch.object(tracker, '_ensure_faiss_tracking') as mock_faiss:
            tracker.ensure_tracking_collection()
            mock_faiss.assert_called_once()
    
    def test_ensure_tracking_collection_dispatch_milvus(self, sample_config, mock_config_manager):
        """Test that ensure_tracking_collection dispatches to Milvus implementation."""
        sample_config.vector_store_backend = "milvus"
        tracker = IngestTracker(sample_config, mock_config_manager)
        
        with patch.object(tracker, '_ensure_milvus_tracking') as mock_milvus:
            tracker.ensure_tracking_collection()
            mock_milvus.assert_called_once()