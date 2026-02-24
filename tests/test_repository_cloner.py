"""
Tests for RepositoryCloner class.
"""
import pytest
import shutil
from pathlib import Path
from unittest.mock import Mock, patch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ingestion_refactored import RepositoryCloner, IngestionConfig


class TestRepositoryCloner:
    """Test cases for RepositoryCloner."""
    
    def test_init(self, sample_config):
        """Test RepositoryCloner initialization."""
        cloner = RepositoryCloner(sample_config)
        
        assert cloner.config == sample_config
    
    @patch('ingestion_refactored.Repo')
    @patch('shutil.rmtree')
    @patch('pathlib.Path.exists')
    @patch('pathlib.Path.rglob')
    def test_clone_repository_success_with_pat(self, mock_rglob, mock_exists, mock_rmtree, mock_repo_class, sample_config, temp_directory):
        """Test successful repository cloning with PAT."""
        sample_config.github_pat = "test_token"
        cloner = RepositoryCloner(sample_config)
        
        # Setup mocks
        mock_exists.return_value = True
        mock_repo = Mock()
        mock_repo.head.commit.hexsha = "abc123def456"
        mock_repo_class.clone_from.return_value = mock_repo
        mock_rglob.return_value = ["file1.py", "file2.md", "file3.txt"]  # Mock 3 files
        
        dest = temp_directory / "test_repo"
        
        result = cloner.clone_repository("https://github.com/test/repo.git", dest)
        
        # Verify directory was removed
        mock_rmtree.assert_called_once_with(dest)
        
        # Verify clone was called with authenticated URL
        expected_url = "https://test_token@github.com/test/repo.git"
        mock_repo_class.clone_from.assert_called_once_with(expected_url, str(dest))
        
        assert result == "abc123def456"
    
    @patch('ingestion_refactored.Repo')
    @patch('shutil.rmtree')
    @patch('pathlib.Path.exists')
    @patch('pathlib.Path.rglob')
    def test_clone_repository_success_without_pat(self, mock_rglob, mock_exists, mock_rmtree, mock_repo_class, sample_config, temp_directory):
        """Test successful repository cloning without PAT."""
        sample_config.github_pat = None
        cloner = RepositoryCloner(sample_config)
        
        # Setup mocks
        mock_exists.return_value = False  # Directory doesn't exist
        mock_repo = Mock()
        mock_repo.head.commit.hexsha = "xyz789uvw012"
        mock_repo_class.clone_from.return_value = mock_repo
        mock_rglob.return_value = ["file1.py"]  # Mock 1 file
        
        dest = temp_directory / "test_repo"
        repo_url = "https://github.com/test/repo.git"
        
        result = cloner.clone_repository(repo_url, dest)
        
        # Verify directory removal was not called
        mock_rmtree.assert_not_called()
        
        # Verify clone was called with original URL
        mock_repo_class.clone_from.assert_called_once_with(repo_url, str(dest))
        
        assert result == "xyz789uvw012"
    
    @patch('ingestion_refactored.Repo')
    @patch('shutil.rmtree')
    @patch('pathlib.Path.exists')
    def test_clone_repository_git_error(self, mock_exists, mock_rmtree, mock_repo_class, sample_config, temp_directory):
        """Test repository cloning with Git error."""
        cloner = RepositoryCloner(sample_config) 
        
        # Setup mocks
        mock_exists.return_value = False
        mock_repo_class.clone_from.side_effect = Exception("Git clone failed")
        
        dest = temp_directory / "test_repo"
        repo_url = "https://github.com/test/repo.git"
        
        with pytest.raises(Exception, match="Git clone failed"):
            cloner.clone_repository(repo_url, dest)
    
    @patch('ingestion_refactored.Repo')
    @patch('builtins.print')
    def test_clone_repository_error_logging(self, mock_print, mock_repo_class, sample_config, temp_directory):
        """Test that clone errors are properly logged."""
        cloner = RepositoryCloner(sample_config)
        
        # Setup mocks
        mock_repo_class.clone_from.side_effect = ValueError("Test error message")
        
        dest = temp_directory / "test_repo"
        repo_url = "https://github.com/test/repo.git"
        
        with pytest.raises(ValueError):
            cloner.clone_repository(repo_url, dest)
        
        # Verify error information was printed
        print_calls = [call[0][0] for call in mock_print.call_args_list]
        assert any("ERROR during clone operation:" in call for call in print_calls)
        assert any("Repository URL:" in call for call in print_calls)
        assert any("Error type: ValueError" in call for call in print_calls)
        assert any("Test error message" in call for call in print_calls)
    
    @patch('ingestion_refactored.Repo')
    @patch('builtins.print')
    @patch('pathlib.Path.rglob')
    def test_clone_repository_success_logging(self, mock_rglob, mock_print, mock_repo_class, sample_config, temp_directory):
        """Test that successful clone operations are properly logged."""
        sample_config.github_pat = "test_token"
        cloner = RepositoryCloner(sample_config)
        
        # Setup mocks
        mock_repo = Mock()
        mock_repo.head.commit.hexsha = "commit123"
        mock_repo_class.clone_from.return_value = mock_repo
        mock_rglob.return_value = ["file1.py", "file2.md"]  # Mock 2 files
        
        dest = temp_directory / "test_repo"
        repo_url = "https://github.com/test/repo.git"
        
        with patch('pathlib.Path.exists', return_value=False):
            cloner.clone_repository(repo_url, dest)
        
        # Verify success information was printed
        print_calls = [call[0][0] for call in mock_print.call_args_list]
        assert any("Starting clone operation for:" in call for call in print_calls)
        assert any("Using authenticated clone (PAT configured)" in call for call in print_calls)
        assert any("Clone successful! Commit SHA: commit123" in call for call in print_calls)
        assert any("Files in cloned repository: 2" in call for call in print_calls)
    
    @patch('ingestion_refactored.Repo')
    @patch('builtins.print')
    @patch('pathlib.Path.rglob')
    def test_clone_repository_public_logging(self, mock_rglob, mock_print, mock_repo_class, sample_config, temp_directory):
        """Test that public clone operations are properly logged."""
        sample_config.github_pat = None
        cloner = RepositoryCloner(sample_config)
        
        # Setup mocks
        mock_repo = Mock()
        mock_repo.head.commit.hexsha = "commit456"
        mock_repo_class.clone_from.return_value = mock_repo
        mock_rglob.return_value = []  # No files
        
        dest = temp_directory / "test_repo"
        repo_url = "https://github.com/test/repo.git"
        
        with patch('pathlib.Path.exists', return_value=False):
            cloner.clone_repository(repo_url, dest)
        
        # Verify public clone information was printed
        print_calls = [call[0][0] for call in mock_print.call_args_list]
        assert any("Using public clone (no PAT)" in call for call in print_calls)
    
    @patch('ingestion_refactored.Repo')
    @patch('shutil.rmtree')
    @patch('builtins.print')
    def test_clone_repository_directory_removal_logging(self, mock_print, mock_rmtree, mock_repo_class, sample_config, temp_directory):
        """Test that directory removal is properly logged."""
        cloner = RepositoryCloner(sample_config)
        
        # Setup mocks
        mock_repo = Mock()
        mock_repo.head.commit.hexsha = "commit789"
        mock_repo_class.clone_from.return_value = mock_repo
        
        dest = temp_directory / "test_repo"
        repo_url = "https://github.com/test/repo.git"
        
        with patch('pathlib.Path.exists', return_value=True), \
             patch('pathlib.Path.rglob', return_value=[]):
            cloner.clone_repository(repo_url, dest)
        
        # Verify directory removal was logged
        print_calls = [call[0][0] for call in mock_print.call_args_list]
        assert any(f"Removing existing directory: {dest}" in call for call in print_calls)
    
    def test_config_access(self, sample_config):
        """Test that the cloner properly stores and accesses config."""
        cloner = RepositoryCloner(sample_config)
        
        assert cloner.config.github_pat == sample_config.github_pat
        assert cloner.config.ollama_base_url == sample_config.ollama_base_url