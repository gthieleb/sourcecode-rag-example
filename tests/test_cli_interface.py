"""
Tests for CLIInterface class.
"""
import pytest
import argparse
import os
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ingestion_refactored import CLIInterface, IngestionConfig, IngestionOrchestrator


class TestCLIInterface:
    """Test cases for CLIInterface."""
    
    def test_init(self):
        """Test CLIInterface initialization."""
        cli = CLIInterface()
        
        assert hasattr(cli, 'config_manager')
        from ingestion_refactored import ConfigManager
        assert isinstance(cli.config_manager, ConfigManager)
    
    @patch('sys.argv', ['ingestion.py', '--repo-name', 'test/repo', '--dot-env'])
    def test_parse_arguments_basic(self):
        """Test basic argument parsing."""
        cli = CLIInterface()
        
        args = cli.parse_arguments()
        
        assert args.repo_name == ['test/repo']
        assert args.repo_names is None
        assert args.use_dotenv is True
    
    @patch('sys.argv', ['ingestion.py', '--repo-names', 'repo1 repo2', '--repo-name', 'repo3'])
    def test_parse_arguments_multiple_repos(self):
        """Test parsing multiple repository specifications."""
        cli = CLIInterface()
        
        args = cli.parse_arguments()
        
        assert args.repo_name == ['repo3']
        assert args.repo_names == 'repo1 repo2'
        assert args.use_dotenv is False
    
    def test_parse_repository_specs_simple_names(self):
        """Test parsing simple repository names."""
        cli = CLIInterface()
        
        result = cli.parse_repository_specs("test/repo1 test/repo2")
        
        expected = [
            ("test/repo1", "https://github.com/test/repo1.git", "test_repo1"),
            ("test/repo2", "https://github.com/test/repo2.git", "test_repo2")
        ]
        assert result == expected
    
    def test_parse_repository_specs_https_urls(self):
        """Test parsing HTTPS repository URLs."""
        cli = CLIInterface()
        
        result = cli.parse_repository_specs(
            "https://github.com/test/repo1 https://github.com/test/repo2.git"
        )
        
        expected = [
            ("test/repo1", "https://github.com/test/repo1.git", "test_repo1"),
            ("test/repo2", "https://github.com/test/repo2.git", "test_repo2")
        ]
        assert result == expected
    
    def test_parse_repository_specs_empty_entries(self):
        """Test parsing repository specs with empty entries."""
        cli = CLIInterface()
        
        result = cli.parse_repository_specs("test/repo1   test/repo2")
        
        expected = [
            ("test/repo1", "https://github.com/test/repo1.git", "test_repo1"),
            ("test/repo2", "https://github.com/test/repo2.git", "test_repo2")
        ]
        assert result == expected
    
    def test_parse_repository_specs_mixed_formats(self):
        """Test parsing mixed repository specification formats."""
        cli = CLIInterface()
        
        result = cli.parse_repository_specs(
            "test/repo1 https://github.com/test/repo2.git"
        )
        
        expected = [
            ("test/repo1", "https://github.com/test/repo1.git", "test_repo1"),
            ("test/repo2", "https://github.com/test/repo2.git", "test_repo2")
        ]
        assert result == expected
    
    def test_collect_repository_specs_from_args(self):
        """Test collecting repository specs from command line arguments."""
        cli = CLIInterface()
        
        args = argparse.Namespace(
            repo_name=['test/repo1'],
            repo_names='test/repo2 test/repo3'
        )
        
        with patch.dict(os.environ, {}, clear=True):
            result = cli.collect_repository_specs(args)
        
        expected = [
            ("test/repo2", "https://github.com/test/repo2.git", "test_repo2"),
            ("test/repo3", "https://github.com/test/repo3.git", "test_repo3"),
            ("test/repo1", "https://github.com/test/repo1.git", "test_repo1")
        ]
        assert result == expected
    
    def test_collect_repository_specs_from_env(self):
        """Test collecting repository specs from environment variable."""
        cli = CLIInterface()
        
        args = argparse.Namespace(
            repo_name=[],
            repo_names=None
        )
        
        with patch.dict(os.environ, {'GITHUB_REPOS': 'env/repo1 env/repo2'}):
            result = cli.collect_repository_specs(args)
        
        expected = [
            ("env/repo1", "https://github.com/env/repo1.git", "env_repo1"),
            ("env/repo2", "https://github.com/env/repo2.git", "env_repo2")
        ]
        assert result == expected
    
    def test_collect_repository_specs_no_repos(self):
        """Test collecting repository specs when none are provided."""
        cli = CLIInterface()
        
        args = argparse.Namespace(
            repo_name=[],
            repo_names=None
        )
        
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="Provide at least one repo"):
                cli.collect_repository_specs(args)
    
    @patch('builtins.print')
    @patch('sys.exit')
    def test_run_dotenv_not_available(self, mock_exit, mock_print):
        """Test running with dotenv requested but not available."""
        cli = CLIInterface()
        cli.config_manager.load_dotenv_if_available = Mock(return_value=False)
        
        with patch.object(cli, 'parse_arguments') as mock_parse:
            mock_parse.return_value = argparse.Namespace(use_dotenv=True)
            
            cli.run()
            
            mock_exit.assert_called_once_with(1)
            print_calls = [call[0][0] for call in mock_print.call_args_list]
            assert any("python-dotenv is not installed" in call for call in print_calls)
    
    @patch('builtins.print')
    @patch('sys.exit')
    def test_run_missing_environment_variable(self, mock_exit, mock_print):
        """Test running with missing required environment variable."""
        cli = CLIInterface()
        cli.config_manager.load_dotenv_if_available = Mock(return_value=True)
        cli.config_manager.load_environment_config = Mock(side_effect=ValueError("GITHUB_PAT is not set"))
        
        with patch.object(cli, 'parse_arguments') as mock_parse:
            mock_parse.return_value = argparse.Namespace(use_dotenv=True)
            
            cli.run()
            
            mock_exit.assert_called_once_with(1)
            print_calls = [call[0][0] for call in mock_print.call_args_list]
            assert any("GITHUB_PAT is not set" in call for call in print_calls)
    
    @patch('builtins.print')
    @patch('sys.exit')
    def test_run_import_error(self, mock_exit, mock_print):
        """Test running with import error."""
        cli = CLIInterface()
        cli.config_manager.load_dotenv_if_available = Mock(return_value=True)
        cli.config_manager.load_environment_config = Mock()
        cli.config_manager.load_vector_store_imports = Mock(side_effect=ImportError("Milvus not found"))
        
        with patch.object(cli, 'parse_arguments') as mock_parse, \
             patch.object(cli, 'collect_repository_specs') as mock_collect:
            mock_parse.return_value = argparse.Namespace(use_dotenv=True)
            mock_collect.return_value = [("test/repo", "https://github.com/test/repo.git", "test_collection")]
            
            cli.run()
            
            mock_exit.assert_called_once_with(1)
            print_calls = [call[0][0] for call in mock_print.call_args_list]
            assert any("Milvus not found" in call for call in print_calls)
    
    @patch('builtins.print')
    @patch('sys.exit')
    def test_run_repository_spec_error(self, mock_exit, mock_print):
        """Test running with repository specification error."""
        cli = CLIInterface()
        cli.config_manager.load_dotenv_if_available = Mock(return_value=True)
        cli.config_manager.load_environment_config = Mock()
        cli.config_manager.load_vector_store_imports = Mock()
        
        with patch.object(cli, 'parse_arguments') as mock_parse, \
             patch.object(cli, 'collect_repository_specs') as mock_collect:
            mock_parse.return_value = argparse.Namespace(use_dotenv=True)
            mock_collect.side_effect = ValueError("No repos provided")
            
            cli.run()
            
            mock_exit.assert_called_once_with(1)
            print_calls = [call[0][0] for call in mock_print.call_args_list]
            assert any("No repos provided" in call for call in print_calls)
    
    @patch('builtins.print')
    @patch('pathlib.Path.mkdir')
    def test_run_success(self, mock_mkdir, mock_print, sample_config):
        """Test successful run execution."""
        cli = CLIInterface()
        
        # Mock all dependencies
        cli.config_manager.load_dotenv_if_available = Mock(return_value=True)
        cli.config_manager.load_environment_config = Mock(return_value=sample_config)
        cli.config_manager.load_vector_store_imports = Mock()
        
        mock_orchestrator = Mock(spec=IngestionOrchestrator)
        
        with patch.object(cli, 'parse_arguments') as mock_parse, \
             patch.object(cli, 'collect_repository_specs') as mock_collect, \
             patch('ingestion_refactored.IngestionOrchestrator', return_value=mock_orchestrator):
            
            mock_parse.return_value = argparse.Namespace(use_dotenv=True)
            mock_collect.return_value = [
                ("test/repo", "https://github.com/test/repo.git", "test_collection")
            ]
            
            cli.run()
            
            # Verify orchestrator was called
            mock_orchestrator.ingest_repository.assert_called_once_with(
                "test/repo", "https://github.com/test/repo.git", "test_collection"
            )
            
            # Verify success messages were printed
            print_calls = [call[0][0] for call in mock_print.call_args_list]
            assert any("Environment variables loaded successfully" in call for call in print_calls)
    
    @patch('builtins.print') 
    @patch('pathlib.Path.mkdir')
    def test_run_ingestion_failure_continues(self, mock_mkdir, mock_print, sample_config):
        """Test that ingestion failure for one repo doesn't stop others."""
        cli = CLIInterface()
        
        # Mock dependencies
        cli.config_manager.load_dotenv_if_available = Mock(return_value=True)
        cli.config_manager.load_environment_config = Mock(return_value=sample_config)
        cli.config_manager.load_vector_store_imports = Mock()
        
        mock_orchestrator = Mock(spec=IngestionOrchestrator)
        mock_orchestrator.ingest_repository.side_effect = [
            Exception("First repo failed"),
            None  # Second repo succeeds
        ]
        
        with patch.object(cli, 'parse_arguments') as mock_parse, \
             patch.object(cli, 'collect_repository_specs') as mock_collect, \
             patch('ingestion_refactored.IngestionOrchestrator', return_value=mock_orchestrator):
            
            mock_parse.return_value = argparse.Namespace(use_dotenv=False)
            mock_collect.return_value = [
                ("test/repo1", "https://github.com/test/repo1.git", "test_collection1"),
                ("test/repo2", "https://github.com/test/repo2.git", "test_collection2")
            ]
            
            cli.run()
            
            # Verify both repositories were attempted
            assert mock_orchestrator.ingest_repository.call_count == 2
            
            # Verify failure message was printed
            print_calls = [call[0][0] for call in mock_print.call_args_list]
            assert any("Failed to ingest test/repo1" in call for call in print_calls)
    
    @patch('builtins.print')
    def test_run_dotenv_success_message(self, mock_print):
        """Test that dotenv success message is printed."""
        cli = CLIInterface()
        cli.config_manager.load_dotenv_if_available = Mock(return_value=True)
        cli.config_manager.load_environment_config = Mock(side_effect=ValueError("Stop here"))
        
        with patch.object(cli, 'parse_arguments') as mock_parse, \
             patch('sys.exit'):
            mock_parse.return_value = argparse.Namespace(use_dotenv=True)
            
            cli.run()
            
            print_calls = [call[0][0] for call in mock_print.call_args_list]
            assert any("Loaded environment variables from .env file" in call for call in print_calls)
    
    def test_parse_repository_specs_edge_cases(self):
        """Test parsing repository specs with edge cases."""
        cli = CLIInterface()
        
        # Empty string
        result = cli.parse_repository_specs("")
        assert result == []
        
        # Only whitespace
        result = cli.parse_repository_specs("   ")  
        assert result == []
        
        # Complex repo names with special characters
        result = cli.parse_repository_specs("my-org/my-repo.name")
        expected = [
            ("my-org/my-repo.name", "https://github.com/my-org/my-repo.name.git", "my-org_my-repo.name")
        ]
        assert result == expected
    
    def test_collect_repository_specs_priority_order(self):
        """Test that repository specs are collected in correct priority order."""
        cli = CLIInterface()
        
        args = argparse.Namespace(
            repo_name=['arg_repo'],
            repo_names='arg_repos_list'
        )
        
        with patch.dict(os.environ, {'GITHUB_REPOS': 'env_repo'}):
            result = cli.collect_repository_specs(args)
        
        # Should have env first, then repo_names, then individual repo_name entries
        repo_names = [repo[0] for repo in result]
        assert repo_names == ['env_repo', 'arg_repos_list', 'arg_repo']