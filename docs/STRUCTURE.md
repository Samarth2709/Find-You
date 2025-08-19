# Project Structure

This document describes the organized structure of the Face Recognition System codebase.

## Directory Layout

```
Facial Detector/
├── README.md                      # Main documentation
├── setup.py                       # Package installation script
├── Makefile                       # Development workflow
├── .gitignore                     # Git ignore rules
├── app.py                         # Main CLI application (legacy)
├── demo.py                        # Interactive demo
├── configure.py                   # Standalone configuration script
│
├── src/                           # Source code package
│   └── face_recognition/          # Main package
│       ├── __init__.py           # Package initialization
│       ├── cli.py                # Package CLI entry point
│       ├── database.py           # SQLite database operations
│       ├── face_engine.py        # Face detection & embeddings
│       ├── recognition.py        # Complete recognition system
│       ├── online_verification.py # SerpAPI identity verification
│       └── configure.py          # Configuration management
│
├── config/                        # Configuration files
│   ├── requirements.txt          # Python dependencies
│   ├── config.json               # User settings (auto-generated)
│   └── env_example.txt           # Environment variables template
│
├── data/                          # Data storage (auto-created)
│   └── faces.db                  # SQLite database (auto-generated)
│
├── tests/                         # Test suite
│   ├── test_system.py            # Core functionality tests
│   └── test_complete_system.py   # End-to-end tests
│
└── docs/                          # Documentation
    ├── Project.md                # Original project specification
    └── STRUCTURE.md              # This file
```

## Package Structure

### Core Modules

#### `src/face_recognition/`
The main package containing all facial recognition functionality.

**Key Components:**

- **`__init__.py`** - Package entry point with main exports
- **`face_engine.py`** - InsightFace integration for detection and embeddings
- **`database.py`** - SQLite storage for users and face data
- **`recognition.py`** - Complete recognition workflow
- **`online_verification.py`** - SerpAPI-based identity verification
- **`configure.py`** - Settings management system
- **`cli.py`** - Command-line interface for installed package

### Application Scripts

#### Root Level Scripts
- **`app.py`** - Legacy CLI application (backward compatibility)
- **`demo.py`** - Interactive demonstration interface
- **`configure.py`** - Standalone configuration script

### Testing

#### `tests/`
- **`test_system.py`** - Unit tests for core components
- **`test_complete_system.py`** - Integration and end-to-end tests

### Documentation

#### `docs/`
- **`Project.md`** - Original project requirements and specifications
- **`STRUCTURE.md`** - This structure documentation

### Configuration

#### `config/`
- **`requirements.txt`** - Python dependencies
- **`config.json`** - User settings (auto-generated, ignored by git)
- **`env_example.txt`** - Template for environment variables

### Data Storage

#### `data/`
- **`faces.db`** - Main SQLite database (auto-generated, ignored by git)

## Import Structure

### Package Imports
When the package is installed, use:
```python
from face_recognition import FaceRecognitionSystem, FaceEngine
from face_recognition.configure import ConfigurationManager
```

### Development Imports
For development and testing:
```python
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from face_recognition import FaceRecognitionSystem
```

## Entry Points

### Command Line Interface
After installation via `pip install -e .`:
- `face-recognition` - Main CLI application
- `face-config` - Configuration interface

### Direct Scripts
For development:
- `python app.py` - Legacy CLI
- `python demo.py` - Interactive demo
- `python configure.py` - Configuration
- `python -m pytest tests/` - Run tests

## Installation

### Development Installation
```bash
pip install -e .
```

### Production Installation
```bash
pip install .
```

### Dependencies
All dependencies are managed in `requirements.txt`:
- `insightface` - Face detection and recognition
- `opencv-python` - Computer vision operations
- `numpy` - Numerical operations
- `requests` - HTTP client for API calls
- `python-dotenv` - Environment variable management
- `Pillow` - Image processing
- `google-search-results` - SerpAPI client

## Configuration Management

### Configuration Files
- **`config/config.json`** - User settings (auto-generated, ignored by git)
- **`.env`** - Environment variables (ignored by git)
- **`config/env_example.txt`** - Template for environment setup
- **`config/requirements.txt`** - Python dependencies

### Settings Categories
1. **Camera Settings** - Device selection, resolution
2. **Recognition Settings** - Thresholds, model parameters
3. **Capture Settings** - Frame counts, timeouts
4. **Database Settings** - Storage location
5. **Online Settings** - API configuration

## Data Storage

### Local Storage
- **`data/faces.db`** - Main SQLite database (ignored by git)
- **`config/config.json`** - User configuration (ignored by git)
- **`.env`** - Environment variables (ignored by git)

### Database Schema
- `users` - User information and metadata
- `face_templates` - Face embeddings and timestamps
- `verification_results` - Online verification history

## Development Workflow

### Adding New Features
1. Implement in appropriate module under `src/face_recognition/`
2. Add to package exports in `__init__.py`
3. Update CLI in `cli.py` if needed
4. Add tests in `tests/`
5. Update documentation

### Testing
```bash
# Run all tests
python -m pytest tests/

# Run specific test
python tests/test_system.py

# Run comprehensive test
python tests/test_complete_system.py
```

### Configuration
```bash
# Use standalone script
python configure.py

# Use package CLI
face-config

# Use legacy CLI
python app.py config
```

This structure provides clear separation of concerns, easy testing, and scalable development while maintaining backward compatibility.
