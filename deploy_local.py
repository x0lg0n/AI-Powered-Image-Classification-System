#!/usr/bin/env python3
"""
Deployment script for local deployment of the AI Image Classification System
"""

import subprocess
import sys
import os
import time

def check_dependencies():
    """Check if all required dependencies are installed"""
    print("Checking dependencies...")
    
    required_packages = [
        'tensorflow',
        'numpy',
        'matplotlib',
        'scikit-learn',
        'seaborn',
        'flask',
        'Pillow'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package} is installed")
        except ImportError:
            print(f"✗ {package} is missing")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\nInstalling missing packages: {', '.join(missing_packages)}")
        subprocess.check_call([sys.executable, '-m', 'pip', 'install'] + missing_packages)
        print("All dependencies installed successfully!")
    else:
        print("All dependencies are already installed!")

def train_model():
    """Train the improved model"""
    print("\nTraining the improved model...")
    try:
        result = subprocess.run([sys.executable, 'transfer_learning_model.py'], 
                              capture_output=True, text=True, timeout=3600)  # 1 hour timeout
        if result.returncode == 0:
            print("Model trained successfully!")
            print(result.stdout)
            return True
        else:
            print("Error training model:")
            print(result.stderr)
            return False
    except subprocess.TimeoutExpired:
        print("Model training timed out!")
        return False
    except Exception as e:
        print(f"Error during model training: {e}")
        return False

def start_flask_app():
    """Start the Flask web application"""
    print("\nStarting Flask web application...")
    try:
        # Start Flask app in the background
        process = subprocess.Popen([sys.executable, 'improved_web_app.py'])
        print(f"Flask app started with PID {process.pid}")
        print("Access the application at: http://localhost:5000")
        return process
    except Exception as e:
        print(f"Error starting Flask app: {e}")
        return None

def main():
    """Main deployment function"""
    print("🚀 AI Image Classification System - Local Deployment")
    print("=" * 50)
    
    # Check and install dependencies
    check_dependencies()
    
    # Ask user what they want to deploy
    print("\nDeployment Options:")
    print("1. Train and deploy improved model with Flask")
    print("2. Deploy existing model with Flask")
    
    choice = input("\nEnter your choice (1-2): ").strip()
    
    processes = []
    
    if choice == "1":
        # Train model and deploy with Flask
        if train_model():
            process = start_flask_app()
            if process:
                processes.append(process)
                
    elif choice == "2":
        # Deploy existing model with Flask
        process = start_flask_app()
        if process:
            processes.append(process)
            
    else:
        print("Invalid choice!")
        return
    
    # Keep the script running
    if processes:
        print(f"\n✅ Deployment completed! {len(processes)} application(s) running.")
        print("\nPress Ctrl+C to stop all applications.")
        
        try:
            # Wait for all processes
            for process in processes:
                process.wait()
        except KeyboardInterrupt:
            print("\n\nStopping all applications...")
            for process in processes:
                process.terminate()
            print("All applications stopped.")
    else:
        print("\n❌ Deployment failed!")

if __name__ == "__main__":
    main()