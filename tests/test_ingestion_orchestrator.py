"""
Tests for IngestionOrchestrator class.
"""
import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ingestion_refactored import IngestionOrchestrator, IngestionConfig, ConfigManager


class TestIngestionOrchestrator:
    """Test cases for IngestionOrchestrator."""
    
    def test_init(self, sample_config, mock_config_manager):
        """Test IngestionOrchestrator initialization."""
        orchestrator = IngestionOrchestrator(sample_config, mock_config_manager)
        
        assert orchestrator.config == sample_config
        assert orchestrator.config_manager == mock_config_manager
        assert hasattr(orchestrator, 'vector_store_manager')
        assert hasattr(orchestrator, 'tracker')
        assert hasattr(orchestrator, 'cloner')
        assert hasattr(orchestrator, 'processor')
    
    @patch('ingestion_refactored.Settings')
    @patch('ingestion_refactored.OllamaEmbedding')
    def test_setup_embeddings(self, mock_embedding_class, mock_settings, sample_config, mock_config_manager):
        """Test embedding setup."""
        orchestrator = IngestionOrchestrator(sample_config, mock_config_manager)
        
        mock_embedding = Mock()
        mock_embedding_class.return_value = mock_embedding
        
        orchestrator.setup_embeddings()
        
        mock_embedding_class.assert_called_once_with(
            model_name=sample_config.ollama_embed_model,
            base_url=sample_config.ollama_base_url
        )
        mock_settings.embed_model = mock_embedding
    
    def test_get_collection_name_repo_strategy(self, sample_config, mock_config_manager):
        """Test collection name generation with repo_name strategy."""
        sample_config.collection_name_strategy = "repo_name"
        orchestrator = IngestionOrchestrator(sample_config, mock_config_manager)
        
        result = orchestrator.get_collection_name("test/repo")
        
        assert result == "test_repo"
    
    def test_get_collection_name_custom_strategy(self, sample_config, mock_config_manager):
        """Test collection name generation with custom strategy."""
        sample_config.collection_name_strategy = "custom_collection"
        orchestrator = IngestionOrchestrator(sample_config, mock_config_manager)
        
        result = orchestrator.get_collection_name("test/repo")
        
        assert result == "custom_collection"
    
    @patch('builtins.print')
    def test_ingest_repository_already_ingested(self, mock_print, sample_config, mock_config_manager):
        """Test repository ingestion when already ingested."""
        orchestrator = IngestionOrchestrator(sample_config, mock_config_manager)
        
        # Mock cloner to return commit SHA
        orchestrator.cloner.clone_repository = Mock(return_value="abc123")
        
        # Mock tracker to return True for already_ingested
        orchestrator.tracker.already_ingested = Mock(return_value=True)
        
        orchestrator.ingest_repository("test/repo", "https://github.com/test/repo.git", "test_collection")
        
        # Verify skip message was printed
        print_calls = [call[0][0] for call in mock_print.call_args_list]
        assert any("Skip repo=test/repo collection=test_collection commit=abc123 (already ingested)" in call for call in print_calls)
        
        # Verify no further processing happened
        orchestrator.tracker.already_ingested.assert_called_once_with("test/repo", "test_collection", "abc123")
    
    @patch('builtins.print')
    def test_ingest_repository_success(self, mock_print, sample_config, mock_config_manager):
        """Test successful repository ingestion."""
        orchestrator = IngestionOrchestrator(sample_config, mock_config_manager)
        
        # Mock all dependencies
        orchestrator.cloner.clone_repository = Mock(return_value="abc123")
        orchestrator.tracker.already_ingested = Mock(return_value=False)
        orchestrator.processor.load_and_filter_documents = Mock(return_value=["doc1", "doc2"])
        orchestrator.processor.add_metadata_to_documents = Mock(return_value=["doc1", "doc2"])
        
        with patch.object(orchestrator, 'setup_embeddings') as mock_setup_embeddings, \
             patch.object(orchestrator, '_create_vector_index') as mock_create_index:
            
            orchestrator.ingest_repository("test/repo", "https://github.com/test/repo.git", "test_collection")
            
            # Verify all steps were called
            mock_setup_embeddings.assert_called_once()
            orchestrator.processor.load_and_filter_documents.assert_called_once()
            orchestrator.processor.add_metadata_to_documents.assert_called_once_with(
                ["doc1", "doc2"], "test/repo", "abc123"
            )
            mock_create_index.assert_called_once_with(
                ["doc1", "doc2"], "test_collection", "test/repo", "abc123"
            )
    
    @patch('builtins.print')
    def test_ingest_repository_no_documents(self, mock_print, sample_config, mock_config_manager):
        """Test repository ingestion when no documents are found."""
        orchestrator = IngestionOrchestrator(sample_config, mock_config_manager)
        
        # Mock dependencies
        orchestrator.cloner.clone_repository = Mock(return_value="abc123")
        orchestrator.tracker.already_ingested = Mock(return_value=False)
        orchestrator.processor.load_and_filter_documents = Mock(return_value=None)  # No documents
        
        with patch.object(orchestrator, 'setup_embeddings'):
            orchestrator.ingest_repository("test/repo", "https://github.com/test/repo.git", "test_collection")
            
            # Should return early without processing
            orchestrator.processor.add_metadata_to_documents.assert_not_called() if hasattr(orchestrator.processor, 'add_metadata_to_documents') else None
    
    @patch('builtins.print')
    def test_ingest_repository_error_handling(self, mock_print, sample_config, mock_config_manager):
        """Test repository ingestion with error handling."""
        orchestrator = IngestionOrchestrator(sample_config, mock_config_manager)
        
        # Mock cloner to raise an exception
        orchestrator.cloner.clone_repository = Mock(side_effect=ValueError("Clone failed"))
        
        with pytest.raises(ValueError, match="Clone failed"):
            orchestrator.ingest_repository("test/repo", "https://github.com/test/repo.git", "test_collection")
        
        # Verify error was logged
        print_calls = [call[0][0] for call in mock_print.call_args_list]
        assert any("🚨 ERROR: Failed to ingest repository test/repo!" in call for call in print_calls)
        assert any("ValueError" in call for call in print_calls)
        assert any("Clone failed" in call for call in print_calls)
    
    @patch('ingestion_refactored.VectorStoreIndex')
    @patch('ingestion_refactored.StorageContext')
    @patch('ingestion_refactored.SentenceSplitter')
    def test_create_vector_index_success(self, mock_splitter_class, mock_storage_context_class, 
                                        mock_index_class, sample_config, mock_config_manager):
        """Test successful vector index creation."""
        orchestrator = IngestionOrchestrator(sample_config, mock_config_manager)
        
        # Mock dependencies
        mock_splitter = Mock()
        mock_splitter_class.return_value = mock_splitter
        
        mock_vector_store = Mock()
        orchestrator.vector_store_manager.create_vector_store = Mock(return_value=mock_vector_store)
        
        mock_storage_context = Mock()
        mock_storage_context_class.from_defaults.return_value = mock_storage_context
        
        mock_index = Mock()
        mock_index.docstore.docs = {"doc1": "content1", "doc2": "content2"}
        mock_index_class.from_documents.return_value = mock_index
        
        documents = ["doc1", "doc2"]
        
        with patch.object(orchestrator.tracker, 'mark_ingested') as mock_mark_ingested:
            orchestrator._create_vector_index(documents, "test_collection", "test/repo", "abc123")
            
            # Verify all components were created correctly
            mock_splitter_class.assert_called_once_with(
                chunk_size=sample_config.chunk_size,
                chunk_overlap=sample_config.chunk_overlap
            )
            
            orchestrator.vector_store_manager.create_vector_store.assert_called_once_with("test_collection")
            mock_storage_context_class.from_defaults.assert_called_once_with(vector_store=mock_vector_store)
            
            mock_index_class.from_documents.assert_called_once_with(
                documents,
                storage_context=mock_storage_context,
                transformations=[mock_splitter],
                show_progress=True
            )
            
            mock_mark_ingested.assert_called_once_with("test/repo", "test_collection", "abc123")
    
    @patch('ingestion_refactored.VectorStoreIndex')
    @patch('builtins.print')
    def test_create_vector_index_ollama_connection_error(self, mock_print, mock_index_class, 
                                                        sample_config, mock_config_manager):
        """Test vector index creation with Ollama connection error."""
        orchestrator = IngestionOrchestrator(sample_config, mock_config_manager)
        
        # Mock Ollama connection error
        mock_index_class.from_documents.side_effect = ConnectionError("Connection to Ollama failed")
        
        documents = ["doc1", "doc2"]
        
        with patch.object(orchestrator.vector_store_manager, 'create_vector_store'), \
             pytest.raises(ConnectionError):
            orchestrator._create_vector_index(documents, "test_collection", "test/repo", "abc123")
        
        # Verify Ollama-specific error message was printed
        print_calls = [call[0][0] for call in mock_print.call_args_list]
        assert any("🚨 ERROR: Cannot connect to Ollama!" in call for call in print_calls)
        assert any(f"Ollama service is not running on {sample_config.ollama_base_url}" in call for call in print_calls)
    
    @patch('ingestion_refactored.VectorStoreIndex')
    @patch('builtins.print')
    def test_create_vector_index_generic_connection_error(self, mock_print, mock_index_class,
                                                         sample_config, mock_config_manager):
        """Test vector index creation with generic connection error."""
        orchestrator = IngestionOrchestrator(sample_config, mock_config_manager)
        
        # Mock generic connection error
        mock_index_class.from_documents.side_effect = ConnectionError("Generic connection error")
        
        documents = ["doc1", "doc2"]
        
        with patch.object(orchestrator.vector_store_manager, 'create_vector_store'), \
             pytest.raises(ConnectionError):
            orchestrator._create_vector_index(documents, "test_collection", "test/repo", "abc123")
        
        # Verify generic connection error message was printed
        print_calls = [call[0][0] for call in mock_print.call_args_list]
        assert any("🚨 ERROR: Connection error!" in call for call in print_calls)
    
    @patch('ingestion_refactored.VectorStoreIndex')
    @patch('builtins.print')
    def test_create_vector_index_generic_error(self, mock_print, mock_index_class,
                                              sample_config, mock_config_manager):
        """Test vector index creation with generic error."""
        orchestrator = IngestionOrchestrator(sample_config, mock_config_manager)
        
        # Mock generic error
        mock_index_class.from_documents.side_effect = RuntimeError("Something went wrong")
        
        documents = ["doc1", "doc2"]
        
        with patch.object(orchestrator.vector_store_manager, 'create_vector_store'), \
             pytest.raises(RuntimeError):
            orchestrator._create_vector_index(documents, "test_collection", "test/repo", "abc123")
        
        # Verify generic error message was printed
        print_calls = [call[0][0] for call in mock_print.call_args_list]
        assert any("🚨 ERROR: Failed to create vector index!" in call for call in print_calls)
        assert any("RuntimeError" in call for call in print_calls)
        assert any("Something went wrong" in call for call in print_calls)
    
    @patch('pathlib.Path.mkdir')
    def test_ingest_repository_work_directory_creation(self, mock_mkdir, sample_config, mock_config_manager):
        """Test that work directory path is created correctly."""
        orchestrator = IngestionOrchestrator(sample_config, mock_config_manager)
        
        # Mock all dependencies to avoid side effects
        orchestrator.cloner.clone_repository = Mock(return_value="abc123")
        orchestrator.tracker.already_ingested = Mock(return_value=True)  # Skip processing
        
        orchestrator.ingest_repository("test/repo", "https://github.com/test/repo.git", "test_collection")
        
        # Verify the clone was called with correct path
        expected_path = Path("./work") / "test__repo"  # Forward slash replaced with double underscore
        orchestrator.cloner.clone_repository.assert_called_once_with(
            "https://github.com/test/repo.git", expected_path
        )
    
    def test_component_initialization(self, sample_config, mock_config_manager):
        """Test that all components are properly initialized."""
        orchestrator = IngestionOrchestrator(sample_config, mock_config_manager)
        
        # Verify all components exist and have correct types
        from ingestion_refactored import VectorStoreManager, IngestTracker, RepositoryCloner, DocumentProcessor
        
        assert isinstance(orchestrator.vector_store_manager, VectorStoreManager)
        assert isinstance(orchestrator.tracker, IngestTracker)
        assert isinstance(orchestrator.cloner, RepositoryCloner)
        assert isinstance(orchestrator.processor, DocumentProcessor)
        
        # Verify they all have the correct config
        assert orchestrator.vector_store_manager.config == sample_config
        assert orchestrator.tracker.config == sample_config  
        assert orchestrator.cloner.config == sample_config
        assert orchestrator.processor.config == sample_config