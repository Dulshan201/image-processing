"""
Assignment 2: Image Processing
This script contains solutions for common image processing tasks including:
1. Coin detection and counting
2. Color circle detection
3. Parking space detection
4. Various image processing techniques
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import measure, morphology
from skimage.feature import blob_dog, blob_log, blob_doh
from sklearn.cluster import KMeans
import os
from pathlib import Path

class ImageProcessor:
    def __init__(self):
        self.current_dir = Path(__file__).parent
        
    def load_image(self, filename, color_mode=cv2.IMREAD_COLOR):
        """Load an image from the current directory"""
        image_path = self.current_dir / filename
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        return cv2.imread(str(image_path), color_mode)
    
    def display_images(self, images, titles, figsize=(15, 5)):
        """Display multiple images in a row"""
        fig, axes = plt.subplots(1, len(images), figsize=figsize)
        if len(images) == 1:
            axes = [axes]
        
        for i, (img, title) in enumerate(zip(images, titles)):
            if len(img.shape) == 3:
                # Convert BGR to RGB for matplotlib
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[i].imshow(img, cmap='gray' if len(img.shape) == 2 else None)
            axes[i].set_title(title)
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def coin_detection(self, image_name='coins.png'):
        """
        Task 1: Coin Detection and Counting
        Uses HoughCircles to detect circular coins
        """
        print("=== COIN DETECTION AND COUNTING ===")
        
        # Load image
        img = self.load_image(image_name)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        gray_blurred = cv2.GaussianBlur(gray, (9, 9), 2)
        
        # Use HoughCircles to detect coins
        circles = cv2.HoughCircles(
            gray_blurred,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=30,
            param1=50,
            param2=30,
            minRadius=10,
            maxRadius=100
        )
        
        # Draw detected circles
        result = img.copy()
        coin_count = 0
        
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            coin_count = len(circles)
            
            for (x, y, r) in circles:
                cv2.circle(result, (x, y), r, (0, 255, 0), 2)
                cv2.circle(result, (x, y), 2, (0, 0, 255), 3)
        
        print(f"Number of coins detected: {coin_count}")
        
        # Display results
        self.display_images([img, gray, result], 
                          ['Original', 'Grayscale', f'Detected Coins ({coin_count})'])
        
        return coin_count, result
    
    def color_circle_detection(self, image_name='ColorCircles.PNG'):
        """
        Task 2: Color Circle Detection
        Detects circles and identifies their colors
        """
        print("=== COLOR CIRCLE DETECTION ===")
        
        # Load image
        img = self.load_image(image_name)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Detect circles using HoughCircles
        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=50,
            param1=50,
            param2=30,
            minRadius=20,
            maxRadius=100
        )
        
        result = img.copy()
        colors_detected = []
        
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            
            for i, (x, y, r) in enumerate(circles):
                # Extract the region of interest (circle area)
                mask = np.zeros(gray.shape, dtype=np.uint8)
                cv2.circle(mask, (x, y), r, 255, -1)
                
                # Get the average color in the circle
                mean_color = cv2.mean(img, mask=mask)[:3]
                
                # Determine color name based on BGR values
                color_name = self.identify_color(mean_color)
                colors_detected.append(color_name)
                
                # Draw circle and label
                cv2.circle(result, (x, y), r, (0, 255, 0), 2)
                cv2.putText(result, f"{color_name}", (x-30, y-r-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        print(f"Colors detected: {colors_detected}")
        
        # Display results
        self.display_images([img, result], 
                          ['Original', 'Color Detection'])
        
        return colors_detected, result
    
    def identify_color(self, bgr_color):
        """Identify color name from BGR values"""
        b, g, r = bgr_color
        
        # Convert to more intuitive thresholds
        if r > 150 and g < 100 and b < 100:
            return "Red"
        elif g > 150 and r < 100 and b < 100:
            return "Green"
        elif b > 150 and r < 100 and g < 100:
            return "Blue"
        elif r > 200 and g > 200 and b < 100:
            return "Yellow"
        elif r > 150 and g < 150 and b > 150:
            return "Magenta"
        elif r < 100 and g > 150 and b > 150:
            return "Cyan"
        elif r > 200 and g > 200 and b > 200:
            return "White"
        elif r < 100 and g < 100 and b < 100:
            return "Black"
        else:
            return "Unknown"
    
    def parking_space_detection(self):
        """
        Task 3: Parking Space Detection
        Analyzes parking lot images to detect occupied/free spaces
        """
        print("=== PARKING SPACE DETECTION ===")
        
        parking_dir = self.current_dir / "Car parking images"
        if not parking_dir.exists():
            print("Car parking images directory not found!")
            return
        
        # Load original reference image
        original_img = cv2.imread(str(parking_dir / "Parking1-Original.jpg"))
        
        # Process each parking image
        parking_images = sorted([f for f in os.listdir(parking_dir) if f.startswith("Parking") and not f.endswith("Original.jpg")])
        
        for img_name in parking_images[:3]:  # Process first 3 images
            current_img = cv2.imread(str(parking_dir / img_name))
            
            if current_img is not None:
                occupied_spaces = self.detect_parking_occupancy(original_img, current_img)
                print(f"{img_name}: {occupied_spaces} occupied spaces detected")
                
                # Display the result
                self.display_images([current_img], [f"{img_name} - {occupied_spaces} occupied"])
    
    def detect_parking_occupancy(self, reference_img, current_img):
        """Detect parking space occupancy by comparing with reference image"""
        # Convert to grayscale
        ref_gray = cv2.cvtColor(reference_img, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(current_img, cv2.COLOR_BGR2GRAY)
        
        # Compute absolute difference
        diff = cv2.absdiff(ref_gray, curr_gray)
        
        # Apply threshold to get binary image
        _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
        
        # Remove noise using morphological operations
        kernel = np.ones((5, 5), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        
        # Find contours (potential cars)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by area (assuming cars have certain size)
        occupied_count = 0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 500:  # Minimum area threshold for a car
                occupied_count += 1
        
        return occupied_count
    
    def edge_detection_comparison(self, image_name='coins.png'):
        """
        Task 4: Edge Detection Techniques Comparison
        Compares different edge detection methods
        """
        print("=== EDGE DETECTION COMPARISON ===")
        
        img = self.load_image(image_name)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Apply different edge detection methods
        edges_canny = cv2.Canny(gray, 50, 150)
        edges_sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        edges_sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        edges_sobel = np.sqrt(edges_sobel_x**2 + edges_sobel_y**2)
        edges_laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        
        # Normalize for display
        edges_sobel = np.uint8(np.absolute(edges_sobel))
        edges_laplacian = np.uint8(np.absolute(edges_laplacian))
        
        # Display results
        self.display_images([gray, edges_canny, edges_sobel, edges_laplacian],
                          ['Original', 'Canny', 'Sobel', 'Laplacian'],
                          figsize=(20, 5))
    
    def morphological_operations(self, image_name='coins.png'):
        """
        Task 5: Morphological Operations
        Demonstrates erosion, dilation, opening, and closing
        """
        print("=== MORPHOLOGICAL OPERATIONS ===")
        
        img = self.load_image(image_name)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Create binary image
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        
        # Define kernel
        kernel = np.ones((5, 5), np.uint8)
        
        # Apply morphological operations
        erosion = cv2.erode(binary, kernel, iterations=1)
        dilation = cv2.dilate(binary, kernel, iterations=1)
        opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        closing = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        # Display results
        self.display_images([binary, erosion, dilation, opening, closing],
                          ['Binary', 'Erosion', 'Dilation', 'Opening', 'Closing'],
                          figsize=(25, 5))
    
    def color_space_analysis(self, image_name='ColorCircles.PNG'):
        """
        Task 6: Color Space Analysis
        Analyzes image in different color spaces
        """
        print("=== COLOR SPACE ANALYSIS ===")
        
        img = self.load_image(image_name)
        
        # Convert to different color spaces
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        
        # Split channels
        b, g, r = cv2.split(img)
        h, s, v = cv2.split(hsv)
        l, a, b_lab = cv2.split(lab)
        
        # Display RGB channels
        self.display_images([r, g, b],
                          ['Red Channel', 'Green Channel', 'Blue Channel'])
        
        # Display HSV channels
        self.display_images([h, s, v],
                          ['Hue', 'Saturation', 'Value'])
        
        # Display LAB channels
        self.display_images([l, a, b_lab],
                          ['Lightness', 'A Channel', 'B Channel'])
    
    def run_all_tasks(self):
        """Run all image processing tasks"""
        print("Starting Assignment 2: Image Processing Tasks\n")
        
        try:
            # Task 1: Coin Detection
            self.coin_detection()
            print("\n" + "="*50 + "\n")
            
            # Task 2: Color Circle Detection
            self.color_circle_detection()
            print("\n" + "="*50 + "\n")
            
            # Task 3: Parking Space Detection
            self.parking_space_detection()
            print("\n" + "="*50 + "\n")
            
            # Task 4: Edge Detection
            self.edge_detection_comparison()
            print("\n" + "="*50 + "\n")
            
            # Task 5: Morphological Operations
            self.morphological_operations()
            print("\n" + "="*50 + "\n")
            
            # Task 6: Color Space Analysis
            self.color_space_analysis()
            
        except Exception as e:
            print(f"Error processing images: {e}")
            print("Make sure all required image files are present in the directory")

def main():
    """Main function to run the image processing assignment"""
    processor = ImageProcessor()
    
    print("Assignment 2: Image Processing")
    print("Choose an option:")
    print("1. Run all tasks")
    print("2. Coin detection only")
    print("3. Color circle detection only")
    print("4. Parking space detection only")
    print("5. Edge detection comparison")
    print("6. Morphological operations")
    print("7. Color space analysis")
    
    choice = input("Enter your choice (1-7): ")
    
    try:
        if choice == '1':
            processor.run_all_tasks()
        elif choice == '2':
            processor.coin_detection()
        elif choice == '3':
            processor.color_circle_detection()
        elif choice == '4':
            processor.parking_space_detection()
        elif choice == '5':
            processor.edge_detection_comparison()
        elif choice == '6':
            processor.morphological_operations()
        elif choice == '7':
            processor.color_space_analysis()
        else:
            print("Invalid choice. Running all tasks...")
            processor.run_all_tasks()
    except KeyboardInterrupt:
        print("\nProcess interrupted by user.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
