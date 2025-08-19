"""
Demo script to showcase the facial recognition system.
This demonstrates registration and recognition without online verification.
"""

import os
import sys

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from face_recognition import FaceRecognitionSystem
from face_recognition.configure import main as configure_main


def main():
    """Run the facial recognition demo."""
    print("🔐 Welcome to Face Recognition System")
    print("====================================")
    
    # Initialize system
    system = FaceRecognitionSystem(db_path="demo_faces.db", recognition_threshold=0.65)
    
    while True:
        print("\n📋 What would you like to do?")
        print()
        print("1. 👤 Scan my face (recognize or register)")
        print("2. 🌐 Verify identity online") 
        print("3. 📝 Manage users")
        print("4. ⚙️  Configure settings")
        print("5. 🚪 Exit")
        print()
        
        choice = input("Choose option (1-5): ").strip()
        
        if choice == '1':
            # Smart face scan - handles both recognition and registration
            print("\n📷 Look at your camera...")
            print("The system will recognize you or help you register if you're new.")
            
            name = system.interactive_recognition()
            if name:
                # Ask if they want online verification
                print(f"\n✅ Ready, {name}!")
                verify = input("🌐 Want to verify your identity online? [y/N]: ")
                if verify.lower().startswith('y'):
                    system.verify_online(name)
            else:
                print("\n❌ Session cancelled")
        
        elif choice == '2':
            # Online verification only
            users = system.db.list_users()
            if not users:
                print("\n❌ No users registered yet. Please scan your face first (option 1).")
                continue
                
            print("\n👥 Select user to verify:")
            for i, name in enumerate(users, 1):
                print(f"  {i}. {name}")
            
            try:
                user_choice = int(input(f"\nChoose user (1-{len(users)}): ")) - 1
                if 0 <= user_choice < len(users):
                    system.verify_online(users[user_choice])
                else:
                    print("❌ Invalid choice")
            except ValueError:
                print("❌ Please enter a number")
        
        elif choice == '3':
            # User management submenu
            print("\n📝 User Management")
            print("1. 📋 List all users")
            print("2. 🗑️  Delete a user")
            print("3. ⬅️  Back to main menu")
            
            mgmt_choice = input("\nChoose option (1-3): ").strip()
            
            if mgmt_choice == '1':
                system.list_users()
                
            elif mgmt_choice == '2':
                users = system.db.list_users()
                if not users:
                    print("\n❌ No users to delete")
                    continue
                    
                print("\n👥 Select user to delete:")
                for i, name in enumerate(users, 1):
                    print(f"  {i}. {name}")
                
                try:
                    user_choice = int(input(f"\nChoose user (1-{len(users)}): ")) - 1
                    if 0 <= user_choice < len(users):
                        name = users[user_choice]
                        confirm = input(f"⚠️  Really delete '{name}'? [y/N]: ")
                        if confirm.lower().startswith('y'):
                            system.delete_user(name)
                            print(f"✅ Deleted {name}")
                    else:
                        print("❌ Invalid choice")
                except ValueError:
                    print("❌ Please enter a number")
        
        elif choice == '4':
            # Configuration
            print("\n⚙️  Opening configuration...")
            system.close()
            configure_main()
            # Reinitialize system with new config
            system = FaceRecognitionSystem(db_path="demo_faces.db")
            print("\n✅ Configuration updated!")
        
        elif choice == '5':
            # Exit
            break
        
        else:
            print("❌ Invalid option. Please choose 1-5.")
    
    # Cleanup
    system.close()
    
    print("\n👋 Thanks for using Face Recognition System!")
    print("💾 Your data is saved in 'demo_faces.db'.")


if __name__ == "__main__":
    main()
