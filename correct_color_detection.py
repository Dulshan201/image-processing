"""
Correct RGB Channel-based Color Circle Detection
This script properly analyzes RGB channels to count colored circles
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def correct_color_detection():
    """
    Properly detect colored circles using RGB channel analysis
    """
    print("RGB Channel Analysis for Color Circle Detection")
    print("="*50)
    
    # Load the image
    img = cv2.imread('ColorCircles.PNG')
    if img is None:
        print("Error: Could not load ColorCircles.PNG")
        return
    
    # Convert BGR to RGB for proper analysis
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Extract RGB channels
    red_channel = img_rgb[:, :, 0]
    green_channel = img_rgb[:, :, 1]
    blue_channel = img_rgb[:, :, 2]
    
    # Create proper yellow channel - only where both red and green are high
    yellow_channel = np.zeros_like(red_channel)
    yellow_condition = (red_channel > 200) & (green_channel > 200) & (blue_channel < 80)
    yellow_channel[yellow_condition] = 255
    
    # Show only original image and the 3 masks
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    plt.imshow(img_rgb)
    plt.title('Original Image')
    plt.axis('off')
    
    # Create CORRECT masks with proper thresholds
    
    # Yellow: High red AND high green, low blue
    yellow_mask = (red_channel > 200) & (green_channel > 200) & (blue_channel < 80)
    
    # Red: High red, low green, low blue
    red_mask = (red_channel > 200) & (green_channel < 50) & (blue_channel < 50)
    
    # Green: High green, low red, low blue (much more lenient)
    green_mask = (green_channel > 120) & (red_channel < 120) & (blue_channel < 120)
    
    # Convert to uint8 for processing
    red_mask = red_mask.astype(np.uint8) * 255
    green_mask = green_mask.astype(np.uint8) * 255
    yellow_mask = yellow_mask.astype(np.uint8) * 255
    
    # Clean up masks
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel)
    yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_CLOSE, kernel)
    
    # Count circles function
    def count_circles(mask, min_area=200):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        count = 0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > min_area:
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter * perimeter)
                    if circularity > 0.3:
                        count += 1
        return count
    
    # Count circles in each mask
    red_count = count_circles(red_mask)
    green_count = count_circles(green_mask)
    yellow_count = count_circles(yellow_mask)
    
    # Display only the 3 masks with proper colors
    plt.subplot(2, 2, 2)
    plt.imshow(red_mask, cmap='Reds')
    plt.title(f'Red Mask ({red_count} circles)')
    plt.axis('off')
    
    plt.subplot(2, 2, 3)
    plt.imshow(green_mask, cmap='Greens')
    plt.title(f'Green Mask ({green_count} circles)')
    plt.axis('off')
    
    plt.subplot(2, 2, 4)
    plt.imshow(yellow_mask, cmap='YlOrRd')
    plt.title(f'Yellow Mask ({yellow_count} circles)')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('correct_color_detection.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print final results
    print(f"No. of yellow circles= {yellow_count}")
    print(f"No. of green circles= {green_count}")
    print(f"No. of red circles= {red_count}")
    
    return red_count, green_count, yellow_count

if __name__ == "__main__":
    correct_color_detection()
