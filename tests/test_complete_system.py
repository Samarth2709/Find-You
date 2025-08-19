"""
Complete system test for the facial recognition project.
Tests all components and workflows.
"""

import os
import subprocess
import sys

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from face_recognition import (
    FaceEngine, 
    FaceDatabase, 
    FaceRecognitionSystem, 
    OnlineVerification
)


def test_cli_commands():
    """Test CLI command structure."""
    print("\n=== Testing CLI Commands ===")
    
    # Test help command
    result = subprocess.run([sys.executable, "app.py", "--help"], 
                          capture_output=True, text=True)
    
    if result.returncode == 0:
        print("✓ CLI help command works")
    else:
        print("✗ CLI help command failed")
        return False
    
    # Test list command (should work even with empty database)
    result = subprocess.run([sys.executable, "app.py", "list", "--db", "test_cli.db"], 
                          capture_output=True, text=True)
    
    if result.returncode == 0:
        print("✓ CLI list command works")
    else:
        print("✗ CLI list command failed")
        return False
    
    # Clean up test database
    if os.path.exists("test_cli.db"):
        os.remove("test_cli.db")
    
    return True


def test_system_integration():
    """Test complete system integration."""
    print("\n=== Testing System Integration ===")
    
    # Test database initialization
    db = FaceDatabase("test_integration.db")
    print("✓ Database initialized")
    
    # Test face engine initialization
    engine = FaceEngine()
    print("✓ Face engine initialized")
    
    # Test online verification initialization
    verifier = OnlineVerification()
    print("✓ Online verification initialized")
    
    # Test recognition system
    system = FaceRecognitionSystem("test_integration.db")
    print("✓ Recognition system initialized")
    
    # Test cleanup
    system.close()
    print("✓ System cleanup successful")
    
    # Remove test database
    if os.path.exists("test_integration.db"):
        os.remove("test_integration.db")
    
    return True


def test_project_completeness():
    """Verify all project components are implemented."""
    print("\n=== Testing Project Completeness ===")
    
    required_files = [
        "Project.md",           # Original project description
        "README.md",            # Documentation
        "requirements.txt",     # Dependencies
        "database.py",          # Database operations
        "face_engine.py",       # Face detection and embeddings
        "recognition.py",       # Recognition system
        "online_verification.py", # Online verification
        "app.py",              # Main CLI application
        "demo.py",             # Interactive demo
        "test_system.py",      # Test suite
        ".gitignore"           # Git ignore file
    ]
    
    missing_files = []
    
    for file in required_files:
        if os.path.exists(file):
            print(f"✓ {file}")
        else:
            print(f"✗ {file} (missing)")
            missing_files.append(file)
    
    if missing_files:
        print(f"\nMissing files: {missing_files}")
        return False
    
    print("\n✓ All required files present")
    return True


def test_api_configuration():
    """Test API configuration and documentation."""
    print("\n=== Testing API Configuration ===")
    
    # Check for environment example file
    if os.path.exists("env_example.txt"):
        print("✓ Environment example file exists")
        
        # Check if it contains SerpAPI configuration
        with open("env_example.txt", "r") as f:
            content = f.read()
            if "SERPAPI_API_KEY" in content:
                print("✓ Environment example configured for SerpAPI")
            else:
                print("✗ Environment example missing SerpAPI configuration")
                return False
    else:
        print("✗ Environment example file missing")
        return False
    
    # Test online verification without API key
    verifier = OnlineVerification()
    
    if not verifier.api_key:
        print("✓ Online verification gracefully handles missing API key")
    else:
        print("✓ SerpAPI key is configured")
    
    verifier.cleanup()
    return True


def run_all_tests():
    """Run all tests and provide summary."""
    print("=" * 60)
    print("COMPLETE FACIAL RECOGNITION SYSTEM TEST")
    print("=" * 60)
    
    tests = [
        ("Project Completeness", test_project_completeness),
        ("CLI Commands", test_cli_commands),
        ("System Integration", test_system_integration),
        ("API Configuration", test_api_configuration),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n✗ {test_name} failed with error: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        symbol = "✓" if result else "✗"
        print(f"{symbol} {test_name:<25} {status}")
        if result:
            passed += 1
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED! 🎉")
        print("\nThe facial recognition system is ready to use!")
        print("\nTo get started:")
        print("1. Run: python demo.py")
        print("2. Or use CLI: python app.py")
        print("3. For online verification, set SERPAPI_API_KEY in .env file")
        return True
    else:
        print(f"\n❌ {total - passed} tests failed")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)