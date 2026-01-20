# AGENTS.md - AI Coding Agent Guidelines for road_scan

## Project Overview

**road_scan** is a Python project for road infrastructure scanning and visualization.

---

## Build/Lint/Test Commands

### Package Management (uv recommended)

```bash
# Install dependencies
uv sync

# Add a dependency
uv add <package>

# Add a dev dependency
uv add --dev <package>

# Update dependencies
uv lock --upgrade
```

### Linting and Formatting (Ruff)

```bash
# Check linting issues
ruff check .

# Fix auto-fixable linting issues
ruff check --fix .

# Format code
ruff format .

# Check formatting without changes
ruff format --check .
```

### Type Checking (mypy)

```bash
# Run type checker
mypy src/

# Run with strict mode
mypy --strict src/
```

### Testing (pytest)

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run a single test file
pytest tests/test_example.py

# Run a single test function
pytest tests/test_example.py::test_function_name

# Run a single test class
pytest tests/test_example.py::TestClassName

# Run a single test method in a class
pytest tests/test_example.py::TestClassName::test_method_name

# Run tests matching a keyword
pytest -k "keyword"

# Run with coverage
pytest --cov=src --cov-report=html

# Run failed tests only
pytest --lf

# Run tests in parallel (if pytest-xdist installed)
pytest -n auto
```

### Combined Commands

```bash
# Full check before commit
ruff check . && ruff format --check . && mypy src/ && pytest

# Quick format and lint fix
ruff check --fix . && ruff format .
```

---

## Code Style Guidelines

### Imports

- Use absolute imports, not relative imports
- Group imports in this order (separated by blank lines):
  1. Standard library imports
  2. Third-party imports
  3. Local application imports
- Sort imports alphabetically within each group
- Use `from __future__ import annotations` for forward references

```python
from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel

from road_scan.core import Scanner
from road_scan.utils import helpers

if TYPE_CHECKING:
    from road_scan.models import ScanResult
```

### Formatting

- Line length: 88 characters (Ruff/Black default)
- Use double quotes for strings
- Use trailing commas in multi-line collections
- 4 spaces for indentation (no tabs)
- Two blank lines between top-level definitions
- One blank line between method definitions

### Type Annotations

- Always use type hints for function parameters and return values
- Use `None` return type explicitly: `def func() -> None:`
- Use `typing.Optional` or `X | None` for optional types
- Use `typing.TypeAlias` for complex type definitions
- Prefer `collections.abc` types over `typing` equivalents

```python
from collections.abc import Callable, Iterable, Mapping

def process_data(
    items: list[str],
    callback: Callable[[str], int] | None = None,
) -> dict[str, int]:
    ...
```

### Naming Conventions

| Element | Convention | Example |
|---------|------------|---------|
| Modules | snake_case | `scan_processor.py` |
| Packages | snake_case | `road_scan/` |
| Classes | PascalCase | `RoadScanner` |
| Functions | snake_case | `process_scan()` |
| Variables | snake_case | `scan_result` |
| Constants | UPPER_SNAKE_CASE | `MAX_SCAN_DEPTH` |
| Private | Leading underscore | `_internal_method()` |
| Type aliases | PascalCase | `ScanCallback` |

### Error Handling

- Use specific exception types, never bare `except:`
- Create custom exceptions inheriting from appropriate base classes
- Include context in error messages
- Use `raise ... from` for exception chaining
- Log exceptions before re-raising when appropriate

```python
class ScanError(Exception):
    """Base exception for scanning errors."""

class ScanFileNotFoundError(ScanError):
    """Raised when scan file is not found."""

def load_scan(path: Path) -> ScanData:
    try:
        with path.open() as f:
            return parse_scan(f.read())
    except FileNotFoundError as e:
        raise ScanFileNotFoundError(f"Scan file not found: {path}") from e
    except json.JSONDecodeError as e:
        raise ScanError(f"Invalid scan format in {path}: {e}") from e
```

### Docstrings

- Use Google-style docstrings
- Document all public modules, classes, and functions
- Include type information in docstrings only when not using type hints

```python
def analyze_road(scan_data: ScanData, threshold: float = 0.5) -> AnalysisResult:
    """Analyze road condition from scan data.

    Args:
        scan_data: The raw scan data to analyze.
        threshold: Minimum confidence threshold for defect detection.

    Returns:
        Analysis result containing detected defects and metrics.

    Raises:
        ScanError: If scan data is corrupted or invalid.
    """
```

### Testing Conventions

- Test files: `test_<module_name>.py`
- Test classes: `Test<ClassName>`
- Test functions: `test_<behavior_being_tested>`
- Use pytest fixtures for setup/teardown
- Use `pytest.mark.parametrize` for data-driven tests
- Keep tests focused and independent

```python
import pytest
from road_scan.scanner import Scanner

class TestScanner:
    @pytest.fixture
    def scanner(self) -> Scanner:
        return Scanner(resolution=100)

    def test_scan_returns_valid_result(self, scanner: Scanner) -> None:
        result = scanner.scan("test_road.jpg")
        assert result.is_valid

    @pytest.mark.parametrize("resolution", [50, 100, 200])
    def test_scan_respects_resolution(self, resolution: int) -> None:
        scanner = Scanner(resolution=resolution)
        assert scanner.resolution == resolution
```

---

## Project Structure

```
road_scan/
├── src/
│   └── road_scan/
│       ├── __init__.py
│       ├── core/           # Core scanning logic
│       ├── models/         # Data models
│       ├── utils/          # Utility functions
│       └── viz/            # Visualization components
├── tests/
│   ├── conftest.py         # Shared fixtures
│   ├── test_core/
│   └── test_models/
├── pyproject.toml
├── README.md
└── AGENTS.md
```

---

## Agent-Specific Rules

1. **Safety first**: Never commit code with secrets or credentials
2. **Tests required**: All new code must have tests; never commit failing tests
3. **Small diffs**: Prefer small, focused commits over large changes
4. **Type safety**: All code must pass mypy strict mode
5. **Lint clean**: All code must pass ruff checks before commit
6. **Ask when unsure**: Flag uncertain changes for manual review
7. **Scope boundaries**: Stay within designated files/directories
8. **Incremental work**: Complete one logical unit before starting the next
