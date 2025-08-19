"""
Demo script to showcase the facial recognition system.
This demonstrates registration and recognition without online verification.
"""

import os
from recognition import FaceRecognitionSystem


def main():
    """Run the facial recognition demo."""
    print("=== Facial Recognition System Demo ===")
    print("\nThis system:")
    print("✓ Detects faces using RetinaFace")
    print("✓ Generates 512-D embeddings using ArcFace")
    print("✓ Stores embeddings locally in SQLite")
    print("✓ Recognizes faces with cosine similarity")
    
    # Initialize system
    system = FaceRecognitionSystem(db_path="demo_faces.db", recognition_threshold=0.65)
    
    while True:
        print("\n--- Options ---")
        print("1. Register new face")
        print("2. Recognize face") 
        print("3. Interactive recognition (auto-register if unknown)")
        print("4. Online identity verification")
        print("5. Complete workflow (recognize + verify online)")
        print("6. List registered users")
        print("7. Delete user")
        print("8. Exit")
        
        choice = input("\nSelect option: ").strip()
        
        if choice == '1':
            # Register new user
            full_name = input("Enter full name: ").strip()
            if full_name:
                print("\nPosition your face in front of the camera.")
                print("The system will capture 5 frames.")
                success = system.register_user(full_name, n_frames=5)
                if success:
                    print(f"\n✓ Successfully registered {full_name}")
                else:
                    print("\n✗ Registration failed")
        
        elif choice == '2':
            # Recognize face
            print("\nPosition your face in front of the camera.")
            name, similarity = system.recognize_from_webcam()
            
            if name:
                print(f"\n✓ Recognized: {name}")
                print(f"  Confidence: {similarity:.3f}")
            else:
                print(f"\n✗ Face not recognized")
                print(f"  Best match similarity: {similarity:.3f}")
                print("  (Threshold: 0.65)")
        
        elif choice == '3':
            # Interactive recognition
            recognized_name = system.interactive_recognition()
            if recognized_name:
                print(f"\n✓ Session complete for: {recognized_name}")
        
        elif choice == '4':
            # Online identity verification
            system.list_users()
            name = input("\nEnter name to verify online: ").strip()
            if name:
                system.verify_online(name)
        
        elif choice == '5':
            # Complete workflow
            print("\nRunning complete workflow...")
            name = system.complete_workflow()
            if name:
                print(f"\n✓ Complete workflow finished for: {name}")
        
        elif choice == '6':
            # List users
            system.list_users()
        
        elif choice == '7':
            # Delete user
            system.list_users()
            name = input("\nEnter name to delete: ").strip()
            if name:
                confirm = input(f"Delete '{name}'? [y/N]: ")
                if confirm.lower().startswith('y'):
                    system.delete_user(name)
        
        elif choice == '8':
            # Exit
            break
        
        else:
            print("Invalid option. Please try again.")
    
    # Cleanup
    system.close()
    
    print("\nDemo complete! Thank you for trying the facial recognition system.")
    print("Your face data has been saved in 'demo_faces.db'.")


if __name__ == "__main__":
    main()
