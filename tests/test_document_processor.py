"""
Tests for DocumentProcessor class.
"""
import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ingestion_refactored import DocumentProcessor, IngestionConfig


class TestDocumentProcessor:
    """Test cases for DocumentProcessor."""
    
    def test_init(self, sample_config):
        """Test DocumentProcessor initialization."""
        processor = DocumentProcessor(sample_config)
        
        assert processor.config == sample_config
    
    @patch('builtins.print')
    def test_analyze_repository_contents(self, mock_print, sample_config, sample_repository_content):
        """Test repository content analysis."""
        processor = DocumentProcessor(sample_config)
        
        processor._analyze_repository_contents(sample_repository_content)
        
        # Verify output was printed
        print_calls = [call[0][0] for call in mock_print.call_args_list]
        assert any("Total files found in repo:" in call for call in print_calls)
        assert any("File extensions found:" in call for call in print_calls)
        assert any("Required extensions:" in call for call in print_calls)
        assert any("Accepted extensionless files:" in call for call in print_calls)
    
    def test_create_file_filter(self, sample_config):
        """Test file filter creation."""
        processor = DocumentProcessor(sample_config)
        
        file_filter = processor._create_file_filter()
        
        # Test accepted extensions
        assert file_filter("test.py") is True
        assert file_filter("config.md") is True
        assert file_filter("script.txt") is True
        
        # Test accepted extensionless files
        assert file_filter("README") is True
        assert file_filter("LICENSE") is True
        
        # Test rejected files
        assert file_filter("test.log") is False
        assert file_filter("data.csv") is False
        assert file_filter("unknown") is False
    
    def test_create_file_filter_case_insensitive(self, sample_config):
        """Test that file filter is case insensitive for extensions and extensionless files."""
        processor = DocumentProcessor(sample_config)
        
        file_filter = processor._create_file_filter()
        
        # Test case insensitive extensions
        assert file_filter("test.PY") is True
        assert file_filter("config.MD") is True
        assert file_filter("script.TXT") is True
        
        # Test case insensitive extensionless files  
        assert file_filter("readme") is True
        assert file_filter("license") is True
        assert file_filter("README") is True
        assert file_filter("License") is True
    
    @patch('ingestion_refactored.SimpleDirectoryReader')
    @patch('builtins.print')
    def test_load_documents_with_filtering_success(self, mock_print, mock_reader_class, sample_config, sample_repository_content):
        """Test successful document loading with filtering."""
        processor = DocumentProcessor(sample_config)
        
        # Create mock documents
        mock_doc1 = Mock()
        mock_doc1.metadata = {'file_path': 'main.py'}
        mock_doc2 = Mock()
        mock_doc2.metadata = {'file_path': 'README'}
        mock_doc3 = Mock()
        mock_doc3.metadata = {'file_path': 'test.log'}  # Should be filtered out
        
        mock_reader = Mock()
        mock_reader.load_data.return_value = [mock_doc1, mock_doc2, mock_doc3]
        mock_reader_class.return_value = mock_reader
        
        with patch.object(processor, '_analyze_repository_contents'):
            result = processor._load_documents_with_filtering(sample_repository_content)
        
        # Should return only the filtered documents (py and extensionless files)
        assert result is not None
        assert len(result) == 2  # main.py and README
        assert result[0] == mock_doc1
        assert result[1] == mock_doc2
    
    @patch('ingestion_refactored.SimpleDirectoryReader')
    @patch('builtins.print')
    def test_load_documents_with_filtering_no_matches(self, mock_print, mock_reader_class, sample_config, sample_repository_content):
        """Test document loading with no matching files."""
        processor = DocumentProcessor(sample_config)
        
        # Create mock documents that don't match filter
        mock_doc1 = Mock()
        mock_doc1.metadata = {'file_path': 'test.log'}
        mock_doc2 = Mock()
        mock_doc2.metadata = {'file_path': 'data.csv'}
        
        mock_reader = Mock()
        mock_reader.load_data.return_value = [mock_doc1, mock_doc2]
        mock_reader_class.return_value = mock_reader
        
        with patch.object(processor, '_analyze_repository_contents'):
            result = processor._load_documents_with_filtering(sample_repository_content)
        
        assert result is None
        
        # Verify error was printed
        print_calls = [call[0][0] for call in mock_print.call_args_list]
        assert any("🚨 ERROR: No supported files found after filtering!" in call for call in print_calls)
    
    @patch('ingestion_refactored.SimpleDirectoryReader')
    @patch('builtins.print')
    def test_load_documents_with_filtering_value_error(self, mock_print, mock_reader_class, sample_config, sample_repository_content):
        """Test document loading with ValueError."""
        processor = DocumentProcessor(sample_config)
        
        mock_reader = Mock()
        mock_reader.load_data.side_effect = ValueError("No files found")
        mock_reader_class.return_value = mock_reader
        
        with patch.object(processor, '_analyze_repository_contents'):
            result = processor._load_documents_with_filtering(sample_repository_content)
        
        assert result is None
        
        # Verify specific error message was printed
        print_calls = [call[0][0] for call in mock_print.call_args_list]
        assert any("🚨 ERROR: SimpleDirectoryReader found no valid files!" in call for call in print_calls)
    
    @patch('ingestion_refactored.SimpleDirectoryReader')
    @patch('builtins.print')
    def test_load_documents_with_filtering_generic_error(self, mock_print, mock_reader_class, sample_config, sample_repository_content):
        """Test document loading with generic error."""
        processor = DocumentProcessor(sample_config)
        
        mock_reader = Mock()
        mock_reader.load_data.side_effect = RuntimeError("Unexpected error")
        mock_reader_class.return_value = mock_reader
        
        with patch.object(processor, '_analyze_repository_contents'):
            result = processor._load_documents_with_filtering(sample_repository_content)
        
        assert result is None
        
        # Verify generic error message was printed
        print_calls = [call[0][0] for call in mock_print.call_args_list]
        assert any("🚨 ERROR: Failed to load documents!" in call for call in print_calls)
        assert any("RuntimeError" in call for call in print_calls)
    
    def test_add_metadata_to_documents(self, sample_config):
        """Test adding metadata to documents."""
        processor = DocumentProcessor(sample_config)
        
        # Create mock documents
        mock_doc1 = Mock()
        mock_doc1.metadata = {'existing': 'data1'}
        mock_doc2 = Mock()
        mock_doc2.metadata = {'existing': 'data2'}
        
        documents = [mock_doc1, mock_doc2]
        
        result = processor.add_metadata_to_documents(
            documents, "test/repo", "abc123def456"
        )
        
        # Verify metadata was added to all documents
        assert result == documents
        assert mock_doc1.metadata['commit_sha'] == "abc123def456"
        assert mock_doc1.metadata['repo'] == "test/repo"
        assert mock_doc1.metadata['existing'] == 'data1'  # Existing metadata preserved
        
        assert mock_doc2.metadata['commit_sha'] == "abc123def456"
        assert mock_doc2.metadata['repo'] == "test/repo"
        assert mock_doc2.metadata['existing'] == 'data2'  # Existing metadata preserved
    
    @patch('ingestion_refactored.SimpleDirectoryReader')
    @patch('builtins.print')
    def test_load_and_filter_documents_integration(self, mock_print, mock_reader_class, sample_config, sample_repository_content):
        """Test the complete load and filter documents workflow."""
        processor = DocumentProcessor(sample_config)
        
        # Create mock documents
        mock_doc1 = Mock()
        mock_doc1.metadata = {'file_path': 'main.py'}
        mock_doc2 = Mock()
        mock_doc2.metadata = {'file_path': 'README.md'}
        
        mock_reader = Mock()
        mock_reader.load_data.return_value = [mock_doc1, mock_doc2]
        mock_reader_class.return_value = mock_reader
        
        result = processor.load_and_filter_documents(sample_repository_content)
        
        assert result is not None
        assert len(result) == 2
        
        # Verify analysis was performed
        print_calls = [call[0][0] for call in mock_print.call_args_list]
        assert any("Scanning directory for indexable files:" in call for call in print_calls)
        assert any("Documents loaded after filtering:" in call for call in print_calls)
    
    def test_config_access(self, sample_config):
        """Test that the processor properly stores and accesses config."""
        processor = DocumentProcessor(sample_config)
        
        assert processor.config.supported_extensions == sample_config.supported_extensions
        assert processor.config.extensionless_files == sample_config.extensionless_files
    
    def test_file_filter_with_path_objects(self, sample_config):
        """Test file filter with Path objects."""
        processor = DocumentProcessor(sample_config)
        
        file_filter = processor._create_file_filter()
        
        # Test with Path objects
        path1 = Path("test.py")
        path2 = Path("README")
        path3 = Path("data.log")
        
        assert file_filter(str(path1)) is True
        assert file_filter(str(path2)) is True
        assert file_filter(str(path3)) is False
    
    @patch('builtins.print')
    def test_analyze_repository_with_nested_structure(self, mock_print, sample_config, temp_directory):
        """Test analysis of repository with nested directory structure."""
        # Create nested repository structure
        repo_dir = temp_directory / "nested_repo"
        repo_dir.mkdir()
        
        (repo_dir / "main.py").write_text("code")
        sub_dir = repo_dir / "submodule"
        sub_dir.mkdir()
        (sub_dir / "helper.js").write_text("js code")
        deep_dir = sub_dir / "deep"
        deep_dir.mkdir()
        (deep_dir / "config.yml").write_text("config")
        
        processor = DocumentProcessor(sample_config)
        
        processor._analyze_repository_contents(repo_dir)
        
        # Should find all files including nested ones
        print_calls = [call[0][0] for call in mock_print.call_args_list]
        assert any("Total files found in repo: 3" in call for call in print_calls)