"""
Assignment 2: Image Processing - Simple Solutions
Individual task scripts for common image processing assignments
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def coin_counting():
    """
    Coin Detection and Counting using HoughCircles
    """
    print("Task 1: Coin Detection and Counting")
    
    # Load the image
    img = cv2.imread('coins.png')
    if img is None:
        print("Error: Could not load coins.png")
        return
    
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur
    gray = cv2.GaussianBlur(gray, (9, 9), 2)
    
    # Detect circles using HoughCircles
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=30,
        param1=50,
        param2=30,
        minRadius=15,
        maxRadius=50
    )
    
    # Draw the circles
    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")
        print(f"Number of coins detected: {len(circles)}")
        
        for (x, y, r) in circles:
            cv2.circle(img, (x, y), r, (0, 255, 0), 2)
            cv2.circle(img, (x, y), 2, (0, 0, 255), 3)
    
    # Save and display result
    cv2.imwrite('coins_detected.png', img)
    
    # Display using matplotlib
    plt.figure(figsize=(10, 8))
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(f'Coin Detection - {len(circles) if circles is not None else 0} coins found')
    plt.axis('off')
    plt.savefig('coin_detection_result.png', dpi=300, bbox_inches='tight')
    plt.show()

def color_detection():
    """
    Color Detection in ColorCircles image using RGB channel separation
    """
    print("Task 2: Color Detection using RGB Channel Analysis")
    
    # Load the image
    img = cv2.imread('ColorCircles.PNG')
    if img is None:
        print("Error: Could not load ColorCircles.PNG")
        return
    
    # Convert BGR to RGB for proper color analysis
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Separate RGB channels
    red_channel = img_rgb[:, :, 0]
    green_channel = img_rgb[:, :, 1] 
    blue_channel = img_rgb[:, :, 2]
    
    # Function to detect circles in a channel
    def detect_circles_in_channel(channel, channel_name, threshold=100):
        # Apply threshold to isolate bright areas in the channel
        _, binary = cv2.threshold(channel, threshold, 255, cv2.THRESH_BINARY)
        
        # Apply morphological operations to clean up
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        circles_count = 0
        result_channel = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            # Filter by area and circularity
            if area > 200:  # Minimum area threshold
                # Calculate circularity
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter * perimeter)
                    
                    # Only count if reasonably circular
                    if circularity > 0.5:
                        circles_count += 1
                        
                        # Draw contour on result
                        cv2.drawContours(result_channel, [contour], -1, (0, 255, 0), 2)
                        
                        # Get center for numbering
                        M = cv2.moments(contour)
                        if M["m00"] != 0:
                            cx = int(M["m10"] / M["m00"])
                            cy = int(M["m01"] / M["m00"])
                            cv2.putText(result_channel, str(circles_count), (cx-10, cy+5),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        return circles_count, result_channel, binary
    
    # Detect circles in each channel
    red_count, red_result, red_binary = detect_circles_in_channel(red_channel, "Red", 150)
    green_count, green_result, green_binary = detect_circles_in_channel(green_channel, "Green", 150)
    blue_count, blue_result, blue_binary = detect_circles_in_channel(blue_channel, "Blue", 150)
    
    # For yellow circles, we need to look for high values in both red AND green channels
    # Yellow = Red + Green
    yellow_mask = cv2.bitwise_and(
        cv2.threshold(red_channel, 150, 255, cv2.THRESH_BINARY)[1],
        cv2.threshold(green_channel, 150, 255, cv2.THRESH_BINARY)[1]
    )
    
    # Clean up yellow mask
    kernel = np.ones((3, 3), np.uint8)
    yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, kernel)
    yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_CLOSE, kernel)
    
    # Count yellow circles
    contours, _ = cv2.findContours(yellow_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    yellow_count = 0
    yellow_result = cv2.cvtColor(yellow_mask, cv2.COLOR_GRAY2RGB)
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 200:
            perimeter = cv2.arcLength(contour, True)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                if circularity > 0.5:
                    yellow_count += 1
                    cv2.drawContours(yellow_result, [contour], -1, (0, 255, 0), 2)
                    M = cv2.moments(contour)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                        cv2.putText(yellow_result, str(yellow_count), (cx-10, cy+5),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    # Print results in required format
    print(f"No. of yellow circles= {yellow_count}")
    print(f"No. of green circles= {green_count}")
    print(f"No. of red circles= {red_count}")
    
    # Create comprehensive visualization
    plt.figure(figsize=(20, 15))
    
    # Original image
    plt.subplot(3, 4, 1)
    plt.imshow(img_rgb)
    plt.title('Original Image')
    plt.axis('off')
    
    # RGB channels
    plt.subplot(3, 4, 2)
    plt.imshow(red_channel, cmap='Reds')
    plt.title('Red Channel')
    plt.axis('off')
    
    plt.subplot(3, 4, 3)
    plt.imshow(green_channel, cmap='Greens')
    plt.title('Green Channel')
    plt.axis('off')
    
    plt.subplot(3, 4, 4)
    plt.imshow(blue_channel, cmap='Blues')
    plt.title('Blue Channel')
    plt.axis('off')
    
    # Binary thresholds
    plt.subplot(3, 4, 5)
    plt.imshow(red_binary, cmap='gray')
    plt.title('Red Threshold')
    plt.axis('off')
    
    plt.subplot(3, 4, 6)
    plt.imshow(green_binary, cmap='gray')
    plt.title('Green Threshold')
    plt.axis('off')
    
    plt.subplot(3, 4, 7)
    plt.imshow(blue_binary, cmap='gray')
    plt.title('Blue Threshold')
    plt.axis('off')
    
    plt.subplot(3, 4, 8)
    plt.imshow(yellow_mask, cmap='gray')
    plt.title('Yellow Mask (R+G)')
    plt.axis('off')
    
    # Detection results
    plt.subplot(3, 4, 9)
    plt.imshow(red_result)
    plt.title(f'Red Circles Detected: {red_count}')
    plt.axis('off')
    
    plt.subplot(3, 4, 10)
    plt.imshow(green_result)
    plt.title(f'Green Circles Detected: {green_count}')
    plt.axis('off')
    
    plt.subplot(3, 4, 11)
    plt.imshow(blue_result)
    plt.title(f'Blue Circles Detected: {blue_count}')
    plt.axis('off')
    
    plt.subplot(3, 4, 12)
    plt.imshow(yellow_result)
    plt.title(f'Yellow Circles Detected: {yellow_count}')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('color_detection_rgb_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return yellow_count, green_count, red_count

def parking_analysis():
    """
    Parking Space Analysis
    """
    print("Task 3: Parking Space Analysis")
    
    parking_dir = Path("Car parking images")
    if not parking_dir.exists():
        print("Error: Car parking images directory not found")
        return
    
    # Load reference image (empty parking lot)
    ref_path = parking_dir / "Parking1-Original.jpg"
    if not ref_path.exists():
        print("Error: Reference image not found")
        return
    
    reference = cv2.imread(str(ref_path))
    ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    
    # Process each parking image
    parking_files = [f for f in parking_dir.glob("Parking*.jpg") if "Original" not in f.name]
    
    results = []
    
    for i, parking_file in enumerate(parking_files[:4]):  # Process first 4 images
        current = cv2.imread(str(parking_file))
        if current is None:
            continue
            
        # Resize current image to match reference image dimensions
        current = cv2.resize(current, (reference.shape[1], reference.shape[0]))
        curr_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
        
        # Calculate difference from reference
        diff = cv2.absdiff(ref_gray, curr_gray)
        
        # Threshold the difference
        _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
        
        # Remove noise
        kernel = np.ones((5, 5), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        
        # Find contours (cars)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Count significant changes (occupied spaces)
        occupied = 0
        result_img = current.copy()
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 500:  # Minimum area for a car
                occupied += 1
                # Draw bounding rectangle
                x, y, w, h = cv2.boundingRect(contour)
                cv2.rectangle(result_img, (x, y), (x+w, y+h), (0, 0, 255), 2)
        
        results.append((parking_file.name, occupied, result_img))
        print(f"{parking_file.name}: {occupied} occupied spaces detected")
    
    # Display results
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, (filename, count, img) in enumerate(results):
        if i < 4:
            axes[i].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            axes[i].set_title(f'{filename}\n{count} occupied spaces')
            axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('parking_analysis_results.png', dpi=300, bbox_inches='tight')
    plt.show()

def edge_detection_demo():
    """
    Edge Detection Techniques Demonstration
    """
    print("Task 4: Edge Detection Techniques")
    
    # Load image
    img = cv2.imread('coins.png')
    if img is None:
        print("Error: Could not load coins.png")
        return
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply different edge detection methods
    # 1. Canny Edge Detection
    edges_canny = cv2.Canny(gray, 50, 150)
    
    # 2. Sobel Edge Detection
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_combined = np.sqrt(sobel_x**2 + sobel_y**2)
    sobel_combined = np.uint8(sobel_combined)
    
    # 3. Laplacian Edge Detection
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    laplacian = np.uint8(np.absolute(laplacian))
    
    # Display results
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 3, 1)
    plt.imshow(gray, cmap='gray')
    plt.title('Original Grayscale')
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.imshow(edges_canny, cmap='gray')
    plt.title('Canny Edge Detection')
    plt.axis('off')
    
    plt.subplot(2, 3, 3)
    plt.imshow(sobel_combined, cmap='gray')
    plt.title('Sobel Edge Detection')
    plt.axis('off')
    
    plt.subplot(2, 3, 4)
    plt.imshow(laplacian, cmap='gray')
    plt.title('Laplacian Edge Detection')
    plt.axis('off')
    
    plt.subplot(2, 3, 5)
    plt.imshow(np.abs(sobel_x), cmap='gray')
    plt.title('Sobel X-direction')
    plt.axis('off')
    
    plt.subplot(2, 3, 6)
    plt.imshow(np.abs(sobel_y), cmap='gray')
    plt.title('Sobel Y-direction')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('edge_detection_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """
    Main function to run all tasks
    """
    print("Assignment 2: Image Processing Tasks")
    print("="*40)
    
    # Run all tasks
    coin_counting()
    print("\n" + "="*40)
    
    color_detection()
    print("\n" + "="*40)
    
    parking_analysis()
    print("\n" + "="*40)
    
    edge_detection_demo()
    print("\n" + "="*40)
    
    print("All tasks completed!")
    print("Results saved as PNG files in the current directory.")

if __name__ == "__main__":
    main()
