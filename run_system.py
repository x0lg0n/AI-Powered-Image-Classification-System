import subprocess
import sys
import os

def main():
    print("AI-Powered Image Classification System")
    print("======================================")
    print("1. Train the model")
    print("2. Run the web application")
    print("3. Both (train and run web app)")
    
    choice = input("Enter your choice (1/2/3): ").strip()
    
    if choice == "1":
        # Train the model
        print("Training the model...")
        subprocess.run([sys.executable, "image_classifier.py"])
        
    elif choice == "2":
        # Run the web application
        print("Starting the web application...")
        # Check if model exists
        if not os.path.exists("image_classifier_model.h5"):
            print("Error: Model file not found. Please train the model first.")
            return
            
        subprocess.run([sys.executable, "web_app.py"])
        
    elif choice == "3":
        # Train the model first, then run the web app
        print("Training the model...")
        result = subprocess.run([sys.executable, "image_classifier.py"])
        
        if result.returncode == 0:
            print("Starting the web application...")
            subprocess.run([sys.executable, "web_app.py"])
        else:
            print("Model training failed. Cannot start web application.")
    else:
        print("Invalid choice. Please enter 1, 2, or 3.")

if __name__ == "__main__":
    main()