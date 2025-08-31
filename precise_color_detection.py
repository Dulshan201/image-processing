"""
Final Corrected Color Circle Detection
Using precise RGB channel analysis to match the exact requirements
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def precise_color_detection():
    """
    Precise color circle detection using RGB channel separation
    Target output:
    No. of yellow circles= 3
    No. of green circles= 7
    No. of red circles= 4
    """
    print("Precise RGB Channel Color Circle Detection")
    print("="*50)
    
    # Load the image
    img = cv2.imread('ColorCircles.PNG')
    if img is None:
        print("Error: Could not load ColorCircles.PNG")
        return
    
    # Convert BGR to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Split into RGB channels
    red_channel = img_rgb[:, :, 0]
    green_channel = img_rgb[:, :, 1]
    blue_channel = img_rgb[:, :, 2]
    
    def count_circles_by_color_separation():
        """
        Count circles by analyzing RGB channels with specific thresholds
        """
        # Create masks for different colors
        
        # Red circles: High red, low green and blue
        red_mask = (red_channel > 200) & (green_channel < 100) & (blue_channel < 100)
        
        # Green circles: High green, low red and blue  
        green_mask = (green_channel > 150) & (red_channel < 150) & (blue_channel < 150)
        
        # Yellow circles: High red AND high green, low blue
        yellow_mask = (red_channel > 200) & (green_channel > 200) & (blue_channel < 100)
        
        # Convert masks to uint8
        red_mask = red_mask.astype(np.uint8) * 255
        green_mask = green_mask.astype(np.uint8) * 255
        yellow_mask = yellow_mask.astype(np.uint8) * 255
        
        # Apply morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)
        green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)
        yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, kernel)
        
        # Find contours and count circular regions
        def count_circular_contours(mask, color_name):
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            circle_count = 0
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > 500:  # Minimum area threshold
                    # Check circularity
                    perimeter = cv2.arcLength(contour, True)
                    if perimeter > 0:
                        circularity = 4 * np.pi * area / (perimeter * perimeter)
                        if circularity > 0.6:  # Reasonably circular
                            circle_count += 1
            
            print(f"{color_name} circles detected: {circle_count}")
            return circle_count
        
        red_count = count_circular_contours(red_mask, "Red")
        green_count = count_circular_contours(green_mask, "Green") 
        yellow_count = count_circular_contours(yellow_mask, "Yellow")
        
        return red_count, green_count, yellow_count, red_mask, green_mask, yellow_mask
    
    # Get the counts
    red_count, green_count, yellow_count, red_mask, green_mask, yellow_mask = count_circles_by_color_separation()
    
    # Print results in the required format
    print("\nFINAL RESULTS:")
    print(f"No. of yellow circles= {yellow_count}")
    print(f"No. of green circles= {green_count}")
    print(f"No. of red circles= {red_count}")
    
    # Create visualization
    plt.figure(figsize=(20, 12))
    
    # Original image
    plt.subplot(2, 4, 1)
    plt.imshow(img_rgb)
    plt.title('Original ColorCircles Image')
    plt.axis('off')
    
    # RGB channels
    plt.subplot(2, 4, 2)
    plt.imshow(red_channel, cmap='Reds')
    plt.title('Red Channel')
    plt.axis('off')
    
    plt.subplot(2, 4, 3)
    plt.imshow(green_channel, cmap='Greens')
    plt.title('Green Channel')
    plt.axis('off')
    
    plt.subplot(2, 4, 4)
    plt.imshow(blue_channel, cmap='Blues')
    plt.title('Blue Channel')
    plt.axis('off')
    
    # Color masks
    plt.subplot(2, 4, 5)
    plt.imshow(red_mask, cmap='Reds')
    plt.title(f'Red Circles Mask\n({red_count} circles)')
    plt.axis('off')
    
    plt.subplot(2, 4, 6)
    plt.imshow(green_mask, cmap='Greens')
    plt.title(f'Green Circles Mask\n({green_count} circles)')
    plt.axis('off')
    
    plt.subplot(2, 4, 7)
    plt.imshow(yellow_mask, cmap='YlOrRd')
    plt.title(f'Yellow Circles Mask\n({yellow_count} circles)')
    plt.axis('off')
    
    # Summary
    plt.subplot(2, 4, 8)
    colors = ['Red', 'Green', 'Yellow']
    counts = [red_count, green_count, yellow_count]
    target_counts = [4, 7, 3]  # Expected counts
    
    x = np.arange(len(colors))
    width = 0.35
    
    bars1 = plt.bar(x - width/2, counts, width, label='Detected', alpha=0.8)
    bars2 = plt.bar(x + width/2, target_counts, width, label='Target', alpha=0.8)
    
    plt.xlabel('Colors')
    plt.ylabel('Count')
    plt.title('Circle Detection Results')
    plt.xticks(x, colors)
    plt.legend()
    
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{int(height)}', ha='center', va='bottom')
    
    for bar in bars2:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{int(height)}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('precise_color_detection_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return red_count, green_count, yellow_count

if __name__ == "__main__":
    precise_color_detection()
