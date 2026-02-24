"""Tests for token-based code splitting in ingestion.py"""
import pytest
from llama_index.core.node_parser import CodeSplitter


class TestTokenBasedCodeSplitting:
    """Test token-based code splitting functionality."""

    def test_python_code_splitter(self):
        """Test CodeSplitter with Python using token mode."""
        try:
            splitter = CodeSplitter(
                language='python',
                chunk_lines=40,
                chunk_lines_overlap=15,
                max_chars=1500,
                count_mode='token',
                max_tokens=512,
            )
        except ImportError as e:
            pytest.skip(f"tree_sitter not available: {e}")
            return

        code = 'def test():\n    return "hello"\n'

        chunks = splitter.split_text(code)

        assert len(chunks) > 0, "Should create at least one chunk"
        for chunk in chunks:
            assert len(chunk) > 0, f"Chunk should be non-empty: {len(chunk)}"

    def test_javascript_code_splitter(self):
        """Test CodeSplitter with JavaScript using token mode."""
        try:
            splitter = CodeSplitter(
                language='javascript',
                chunk_lines=40,
                chunk_lines_overlap=15,
                max_chars=1500,
                count_mode='token',
                max_tokens=512,
            )
        except ImportError as e:
            pytest.skip(f"tree_sitter not available: {e}")
            return

        code = 'function test() { return 1; }\n'

        chunks = splitter.split_text(code)

        assert len(chunks) > 0, "Should create at least one chunk"
        for chunk in chunks:
            assert len(chunk) > 0, f"Chunk should be non-empty: {len(chunk)}"

    def test_java_code_splitter(self):
        """Test CodeSplitter with Java using token mode."""
        try:
            splitter = CodeSplitter(
                language='java',
                chunk_lines=40,
                chunk_lines_overlap=15,
                max_chars=1500,
                count_mode='token',
                max_tokens=512,
            )
        except ImportError as e:
            pytest.skip(f"tree_sitter not available: {e}")
            return

        code = 'public class Test { }\n'

        chunks = splitter.split_text(code)

        assert len(chunks) > 0, "Should create at least one chunk"
        for chunk in chunks:
            assert len(chunk) > 0, f"Chunk should be non-empty: {len(chunk)}"
    def test_cpp_code_splitter(self):
        """Test CodeSplitter with C++ using token mode."""
        try:
            splitter = CodeSplitter(
                language='cpp',
                chunk_lines=40,
                chunk_lines_overlap=15,
                max_chars=1500,
                count_mode='token',
                max_tokens=512,
            )
        except ImportError as e:
            pytest.skip(f"tree_sitter not available: {e}")
            return

        code = 'class Test { }\n'

        chunks = splitter.split_text(code)

        assert len(chunks) > 0, "Should create at least one chunk"
        for chunk in chunks:
            assert len(chunk) > 0, f"Chunk should be non-empty: {len(chunk)}"
