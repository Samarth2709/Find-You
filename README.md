# Facial Recognition System

A privacy-conscious facial recognition system that uses state-of-the-art deep learning models for face detection and recognition. The system stores face embeddings (not photos) locally and provides optional online identity verification.

## Features

- **Face Detection**: Uses RetinaFace for robust face detection
- **Face Recognition**: ArcFace model generates 512-dimensional embeddings
- **Local Storage**: SQLite database stores embeddings (not photos)
- **Privacy-First**: Requires explicit consent, stores only mathematical representations
- **High Accuracy**: Cosine similarity matching with configurable thresholds

## System Architecture

### Core Components

1. **Face Engine** (`face_engine.py`)
   - InsightFace integration
   - Face detection and embedding generation
   - Webcam capture interface
   - Cosine similarity calculation

2. **Database** (`database.py`)
   - SQLite schema management
   - User and template storage
   - Verification result tracking
   - CRUD operations

3. **Recognition System** (`recognition.py`)
   - Combines face engine and database
   - Registration workflow
   - Recognition with threshold matching
   - Interactive flows

## Installation

### Quick Start
```bash
# Install dependencies
pip install -r config/requirements.txt

# Development installation
make install-dev
```

### Package Installation
```bash
# Production installation
pip install .

# Development installation
pip install -e .
```

## Usage

### Command Line Interface

After installation:
```bash
# Main application
face-recognition

# Configuration
face-config
```

### Development Scripts

```bash
# Interactive demo
make demo
# or
python demo.py

# Main application
make run
# or 
python app.py

# Configuration
make config
# or
python configure.py
```

### Testing

```bash
# Quick test
make test

# Comprehensive testing
make test-all

# Individual tests
python tests/test_system.py
python tests/test_complete_system.py
```

## How It Works

### Face Detection
- Captures frames from webcam
- Detects faces using RetinaFace
- Selects the largest face if multiple detected

### Registration Process
1. Capture 5 frames with face detection
2. Generate embeddings for each frame
3. Average embeddings for robustness
4. Store in local database with consent

### Recognition Process
1. Capture single frame from webcam
2. Generate embedding
3. Compare against all stored templates
4. Return match if similarity ≥ 0.65

### Similarity Thresholds
- **Recognition**: 0.65 (stricter)
- **Verification**: 0.60 (for online checks)

## Database Schema

```sql
-- Users table
users(
  id INTEGER PRIMARY KEY,
  full_name TEXT UNIQUE NOT NULL,
  created_at TIMESTAMP
)

-- Face templates
face_templates(
  id INTEGER PRIMARY KEY,
  user_id INTEGER,
  embedding BLOB,  -- 512-D vector
  created_at TIMESTAMP
)

-- Verification results (for online checks)
verification_results(
  id INTEGER PRIMARY KEY,
  user_id INTEGER,
  image_url TEXT,
  similarity_score REAL,
  is_verified BOOLEAN,
  checked_at TIMESTAMP
)
```

## Privacy & Security

- **No photos stored**: Only mathematical embeddings
- **Local-only storage**: No cloud dependencies
- **Explicit consent**: Required before registration
- **Easy deletion**: Simple user removal command
- **Transparent**: Shows confidence scores

## Technical Details

- **Face Detector**: RetinaFace (via InsightFace)
- **Embedding Model**: ArcFace (512-dimensional)
- **Similarity Metric**: Cosine similarity
- **Storage**: SQLite with pickled NumPy arrays
- **Models**: buffalo_l (balance of speed and accuracy)

## Requirements

- Python 3.10+
- Webcam
- macOS/Linux/Windows
- ~300MB for models

## Project Structure

```
src/face_recognition/          # Main package
├── __init__.py               # Package exports  
├── cli.py                    # CLI entry point
├── database.py               # SQLite operations
├── face_engine.py            # Face detection & embeddings
├── recognition.py            # Recognition system
├── online_verification.py    # Online verification
└── configure.py              # Configuration management

config/                       # Configuration files
├── requirements.txt          # Dependencies
├── config.json               # User settings (auto-generated)
└── env_example.txt           # Environment template

data/                         # Data storage
└── faces.db                  # Database (auto-generated)

tests/                        # Test suite
docs/                         # Documentation
```

See [docs/STRUCTURE.md](docs/STRUCTURE.md) for detailed documentation.

## Development

### Setup Development Environment
```bash
make setup-dev
```

### Code Quality
```bash
make lint      # Check code quality
make format    # Format code
make clean     # Clean temporary files
```

### Building Package
```bash
make build     # Build distribution
make check     # Verify package
```

## Next Steps

The system is designed to be extended with:
- Online identity verification (SerpAPI Google Images)
- Multi-factor authentication
- Liveness detection
- Cloud deployment
- REST API

## License

This is a demonstration project for educational purposes.
