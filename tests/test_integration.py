"""
Integration tests for the ingestion system.
"""
import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ingestion_refactored import (
    IngestionConfig, 
    ConfigManager, 
    IngestionOrchestrator,
    CLIInterface
)


@pytest.mark.integration
class TestIngestionIntegration:
    """Integration tests for the complete ingestion workflow."""
    
    @patch('ingestion_refactored.Repo')
    @patch('ingestion_refactored.SimpleDirectoryReader')
    @patch('ingestion_refactored.VectorStoreIndex')
    @patch('ingestion_refactored.Settings')
    @patch('ingestion_refactored.OllamaEmbedding')
    def test_end_to_end_ingestion_faiss(self, mock_embedding, mock_settings, mock_index_class, 
                                       mock_reader_class, mock_repo_class, sample_config, temp_directory):
        """Test complete end-to-end ingestion workflow with FAISS."""
        sample_config.vector_store_backend = "faiss"
        
        # Setup mock repository
        repo_dir = temp_directory / "test_repo"
        repo_dir.mkdir()
        (repo_dir / "main.py").write_text("print('test')")
        (repo_dir / "README.md").write_text("# Test")
        
        # Mock Git clone
        mock_repo = Mock()
        mock_repo.head.commit.hexsha = "abc123"
        mock_repo_class.clone_from.return_value = mock_repo
        
        # Mock document loading
        mock_doc1 = Mock()
        mock_doc1.metadata = {'file_path': 'main.py'}
        mock_doc2 = Mock()
        mock_doc2.metadata = {'file_path': 'README.md'}
        
        mock_reader = Mock()
        mock_reader.load_data.return_value = [mock_doc1, mock_doc2]
        mock_reader_class.return_value = mock_reader
        
        # Mock vector index creation
        mock_index = Mock()
        mock_index.docstore.docs = {"doc1": "content1", "doc2": "content2"}
        mock_index_class.from_documents.return_value = mock_index
        
        # Create config manager with FAISS imports
        config_manager = ConfigManager()
        config_manager._vector_store_imports = {
            "faiss": {
                "FaissVectorStore": Mock(),
                "faiss": Mock()
            }
        }
        config_manager._vector_store_imports["faiss"]["faiss"].IndexFlatL2 = Mock()
        
        # Run ingestion
        orchestrator = IngestionOrchestrator(sample_config, config_manager)
        
        with patch('pathlib.Path.rglob', return_value=[repo_dir / "main.py", repo_dir / "README.md"]), \
             patch('pathlib.Path.mkdir'), \
             patch('pathlib.Path.exists', return_value=False), \
             patch('pathlib.Path.write_text'), \
             patch('json.loads', return_value=[]), \
             patch('json.dumps'):
            
            orchestrator.ingest_repository(
                "test/repo", 
                "https://github.com/test/repo.git",
                "test_collection"
            )
        
        # Verify the workflow executed correctly
        mock_repo_class.clone_from.assert_called_once()
        mock_reader_class.assert_called_once()
        mock_index_class.from_documents.assert_called_once()
    
    @patch.dict('os.environ', {
        'GITHUB_PAT': 'test_token',
        'VECTOR_STORE_BACKEND': 'faiss',
        'GITHUB_REPOS': 'test/repo'
    })
    @patch('ingestion_refactored.IngestionOrchestrator')
    @patch('sys.argv', ['ingestion.py'])
    def test_cli_integration(self, mock_orchestrator_class):
        """Test CLI integration workflow."""
        mock_orchestrator = Mock()
        mock_orchestrator_class.return_value = mock_orchestrator
        
        cli = CLIInterface()
        
        with patch.object(cli.config_manager, 'load_vector_store_imports'), \
             patch('pathlib.Path.mkdir'):
            
            cli.run()
        
        # Verify orchestrator was created and called
        mock_orchestrator_class.assert_called_once()
        mock_orchestrator.ingest_repository.assert_called_once_with(
            "test/repo", 
            "https://github.com/test/repo.git",
            "test_repo"
        )
    
    def test_config_to_orchestrator_flow(self, mock_environment_variables):
        """Test configuration loading and orchestrator creation flow."""
        config_manager = ConfigManager()
        config_manager._vector_store_imports = {
            "faiss": {
                "FaissVectorStore": Mock(),
                "faiss": Mock()
            }
        }
        
        # Load configuration
        config = config_manager.load_environment_config()
        
        # Create orchestrator with config
        orchestrator = IngestionOrchestrator(config, config_manager)
        
        # Verify configuration was passed through correctly
        assert orchestrator.config == config
        assert orchestrator.config.github_pat == "test_token"
        assert orchestrator.config.vector_store_backend == "faiss"
    
    @patch('pathlib.Path.write_text')
    @patch('pathlib.Path.read_text')
    @patch('pathlib.Path.exists')
    @patch('json.loads')
    @patch('json.dumps')
    def test_tracking_integration(self, mock_dumps, mock_loads, mock_exists, 
                                 mock_read_text, mock_write_text, sample_config, mock_config_manager):
        """Test tracking integration across multiple ingestion attempts."""
        sample_config.vector_store_backend = "faiss"
        
        # Setup tracker
        from ingestion_refactored import IngestTracker
        tracker = IngestTracker(sample_config, mock_config_manager)
        
        # Mock file operations
        mock_exists.return_value = True
        mock_read_text.return_value = '[]'
        mock_loads.return_value = []
        mock_dumps.return_value = '[{"repo": "test/repo", "collection": "test_collection", "commit_sha": "abc123"}]'
        
        # First check - should not be ingested
        assert tracker.already_ingested("test/repo", "test_collection", "abc123") is False
        
        # Mark as ingested
        tracker.mark_ingested("test/repo", "test_collection", "abc123")
        
        # Verify write was called
        mock_write_text.assert_called()
        
        # Second check - simulate that it's now ingested
        mock_loads.return_value = [{"repo": "test/repo", "collection": "test_collection", "commit_sha": "abc123"}]
        assert tracker.already_ingested("test/repo", "test_collection", "abc123") is True


@pytest.mark.slow 
class TestComponentInteraction:
    """Test interactions between components."""
    
    def test_config_manager_to_vector_store_manager(self, sample_config):
        """Test ConfigManager to VectorStoreManager interaction."""
        config_manager = ConfigManager()
        config_manager._vector_store_imports = {
            "faiss": {
                "FaissVectorStore": Mock(),
                "faiss": Mock()
            }
        }
        
        from ingestion_refactored import VectorStoreManager
        vector_store_manager = VectorStoreManager(sample_config, config_manager)
        
        # Test that imports are available
        assert vector_store_manager._imports == config_manager._vector_store_imports["faiss"]
        
        # Test vector store creation
        with patch('pathlib.Path.mkdir'):
            vector_store = vector_store_manager.create_vector_store("test_collection")
            assert vector_store is not None
    
    def test_orchestrator_component_coordination(self, sample_config, mock_config_manager):
        """Test that orchestrator properly coordinates all components."""
        orchestrator = IngestionOrchestrator(sample_config, mock_config_manager)
        
        # Verify all components are created
        assert orchestrator.vector_store_manager is not None
        assert orchestrator.tracker is not None
        assert orchestrator.cloner is not None
        assert orchestrator.processor is not None
        
        # Verify they all have the same config
        assert orchestrator.vector_store_manager.config == sample_config
        assert orchestrator.tracker.config == sample_config
        assert orchestrator.cloner.config == sample_config
        assert orchestrator.processor.config == sample_config
    
    def test_document_processor_to_vector_store_flow(self, sample_config, mock_config_manager, temp_directory):
        """Test document processing to vector store creation flow."""
        # Create mock repository content
        repo_dir = temp_directory / "test_repo"
        repo_dir.mkdir()
        (repo_dir / "main.py").write_text("print('test')")
        (repo_dir / "README.md").write_text("# Test")
        
        # Create processor
        from ingestion_refactored import DocumentProcessor
        processor = DocumentProcessor(sample_config)
        
        # Mock document loading
        with patch('ingestion_refactored.SimpleDirectoryReader') as mock_reader_class:
            mock_doc1 = Mock()
            mock_doc1.metadata = {'file_path': 'main.py'}
            mock_doc2 = Mock()
            mock_doc2.metadata = {'file_path': 'README.md'}
            
            mock_reader = Mock()
            mock_reader.load_data.return_value = [mock_doc1, mock_doc2]
            mock_reader_class.return_value = mock_reader
            
            # Process documents
            documents = processor.load_and_filter_documents(repo_dir)
            
            assert documents is not None
            assert len(documents) == 2  # Both .py and .md files should be included
            
            # Add metadata
            documents_with_metadata = processor.add_metadata_to_documents(
                documents, "test/repo", "abc123"
            )
            
            # Verify metadata was added
            for doc in documents_with_metadata:
                assert doc.metadata['repo'] == "test/repo"
                assert doc.metadata['commit_sha'] == "abc123"


@pytest.mark.requires_ollama
class TestExternalDependencies:
    """Tests for external dependency integration (marked to skip if not available)."""
    
    def test_ollama_embedding_setup(self, sample_config, mock_config_manager):
        """Test Ollama embedding setup (requires Ollama service)."""
        orchestrator = IngestionOrchestrator(sample_config, mock_config_manager)
        
        with patch('ingestion_refactored.OllamaEmbedding') as mock_embedding_class, \
             patch('ingestion_refactored.Settings') as mock_settings:
            
            orchestrator.setup_embeddings()
            
            mock_embedding_class.assert_called_once_with(
                model_name=sample_config.ollama_embed_model,
                base_url=sample_config.ollama_base_url
            )
    
    @patch('ingestion_refactored.VectorStoreIndex')
    def test_vector_index_creation_with_connection_error(self, mock_index_class, 
                                                        sample_config, mock_config_manager):
        """Test vector index creation with connection error handling."""
        orchestrator = IngestionOrchestrator(sample_config, mock_config_manager)
        
        # Mock connection error
        mock_index_class.from_documents.side_effect = ConnectionError("Connection to Ollama failed")
        
        documents = [Mock(), Mock()]
        
        with patch.object(orchestrator.vector_store_manager, 'create_vector_store'), \
             pytest.raises(ConnectionError):
            orchestrator._create_vector_index(documents, "test_collection", "test/repo", "abc123")


@pytest.mark.unit 
class TestErrorPropagation:
    """Test error handling and propagation across components."""
    
    def test_clone_error_propagation(self, sample_config, mock_config_manager):
        """Test that clone errors are properly propagated."""
        orchestrator = IngestionOrchestrator(sample_config, mock_config_manager)
        
        # Mock cloner to raise error
        orchestrator.cloner.clone_repository = Mock(side_effect=RuntimeError("Clone failed"))
        
        with pytest.raises(RuntimeError, match="Clone failed"):
            orchestrator.ingest_repository("test/repo", "https://github.com/test/repo.git", "test_collection")
    
    def test_document_processing_error_handling(self, sample_config, mock_config_manager):
        """Test document processing error handling."""
        orchestrator = IngestionOrchestrator(sample_config, mock_config_manager)
        
        # Mock successful clone but failed document processing
        orchestrator.cloner.clone_repository = Mock(return_value="abc123")
        orchestrator.tracker.already_ingested = Mock(return_value=False)
        orchestrator.processor.load_and_filter_documents = Mock(return_value=None)  # No documents found
        
        # Should complete without error (early return)
        with patch.object(orchestrator, 'setup_embeddings'):
            orchestrator.ingest_repository("test/repo", "https://github.com/test/repo.git", "test_collection")
        
        # Verify it didn't try to process further
        orchestrator.processor.add_metadata_to_documents.assert_not_called() if hasattr(orchestrator.processor, 'add_metadata_to_documents') else None