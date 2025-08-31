"""
Setup script for Assignment 2: Image Processing
This script installs required dependencies and runs the assignment
"""

import subprocess
import sys
import os

def install_requirements():
    """Install required packages"""
    requirements = [
        'opencv-python',
        'numpy',
        'matplotlib',
        'scikit-image',
        'scikit-learn',
        'Pillow'
    ]
    
    print("Installing required packages...")
    for package in requirements:
        try:
            print(f"Installing {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"✓ {package} installed successfully")
        except subprocess.CalledProcessError:
            print(f"✗ Failed to install {package}")
    
    print("\nAll packages installation attempted.")

def check_images():
    """Check if required images exist"""
    required_images = ['coins.png', 'ColorCircles.PNG']
    missing_images = []
    
    for image in required_images:
        if not os.path.exists(image):
            missing_images.append(image)
    
    # Check parking images directory
    if not os.path.exists('Car parking images'):
        missing_images.append('Car parking images directory')
    
    if missing_images:
        print(f"Warning: Missing images/directories: {missing_images}")
        return False
    else:
        print("All required images found!")
        return True

def main():
    print("Assignment 2: Image Processing Setup")
    print("="*40)
    
    # Install requirements
    install_requirements()
    
    print("\n" + "="*40)
    
    # Check for images
    images_present = check_images()
    
    print("\n" + "="*40)
    
    if images_present:
        print("Setup complete! You can now run:")
        print("python simple_image_processing.py")
    else:
        print("Setup complete, but some images are missing.")
        print("Please ensure all required images are in the directory.")
        print("Then run: python simple_image_processing.py")

if __name__ == "__main__":
    main()
