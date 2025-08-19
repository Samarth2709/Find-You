#!/usr/bin/env python3
"""
Main CLI application for the facial recognition system.
Implements the complete workflow as described in the project specification.
"""

import argparse
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from face_recognition import FaceRecognitionSystem
from face_recognition.configure import main as configure_main


def main():
    """Main entry point for the facial recognition CLI."""
    
    parser = argparse.ArgumentParser(
        description="Facial Recognition System - Detect, Register, and Verify Faces",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python app.py                          # Run full workflow (recognize or register + online check)
  python app.py register                 # Register a new user
  python app.py recognize                # Recognize a face
  python app.py check-online "John Doe"  # Verify a user online
  python app.py list                     # List all users
  python app.py delete "John Doe"        # Delete a user
  python app.py config                   # Configure settings
        """
    )
    
    parser.add_argument(
        'command', 
        nargs='?', 
        choices=['register', 'recognize', 'check-online', 'list', 'delete', 'config'],
        help='Command to execute (default: run full workflow)'
    )
    
    parser.add_argument(
        '--name', 
        type=str,
        help='Full name for check-online or delete commands'
    )
    
    parser.add_argument(
        '--db', 
        type=str, 
        default='data/faces.db',
        help='Database file path (default: data/faces.db)'
    )
    
    parser.add_argument(
        '--threshold', 
        type=float, 
        default=0.65,
        help='Recognition threshold (default: 0.65)'
    )
    
    parser.add_argument(
        '--no-online', 
        action='store_true',
        help='Skip online verification in full workflow'
    )
    
    args = parser.parse_args()
    
    # Initialize the recognition system
    try:
        system = FaceRecognitionSystem(args.db, args.threshold)
    except Exception as e:
        print(f"Error initializing system: {e}")
        return 1
    
    try:
        if args.command == 'register':
            # Register new user
            full_name = input("Enter full name: ").strip()
            if full_name:
                success = system.register_user(full_name, n_frames=5)
                if not success:
                    return 1
            else:
                print("Name is required for registration")
                return 1
        
        elif args.command == 'recognize':
            # Recognize face only
            name, similarity = system.recognize_from_webcam()
            if name:
                print(f"\n✓ Recognized: {name} (confidence: {similarity:.3f})")
            else:
                print(f"\n✗ Face not recognized (best match: {similarity:.3f})")
                return 1
        
        elif args.command == 'check-online':
            # Online verification only
            name = args.name
            if not name:
                name = input("Enter full name to verify: ").strip()
            
            if name:
                verified = system.verify_online(name)
                if not verified:
                    return 1
            else:
                print("Name is required for online verification")
                return 1
        
        elif args.command == 'list':
            # List all users
            system.list_users()
        
        elif args.command == 'delete':
            # Delete user
            name = args.name
            if not name:
                name = input("Enter name to delete: ").strip()
            
            if name:
                confirm = input(f"Delete '{name}'? [y/N]: ")
                if confirm.lower().startswith('y'):
                    system.delete_user(name)
            else:
                print("Name is required for deletion")
                return 1
        
        elif args.command == 'config':
            # Open configuration interface
            system.close()  # Close current system first
            configure_main()
            return 0
        
        else:
            # Default: Simple face scan workflow
            print("🔐 Face Recognition System")
            print("=========================")
            print("📷 Look at your camera to get started...")
            
            name = system.complete_workflow(perform_online_check=not args.no_online)
            
            if name:
                print(f"\n✅ Welcome, {name}!")
            else:
                print("\n❌ No face detected or session cancelled")
                return 1
    
    except KeyboardInterrupt:
        print("\n\nOperation cancelled by user")
        return 1
    except Exception as e:
        print(f"\nError: {e}")
        return 1
    finally:
        system.close()
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
