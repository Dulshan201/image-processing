"""
Final Corrected Color Circle Detection
Properly detects red, green, and yellow circles (no blue circles exist)
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def final_color_detection():
    """
    Correctly detect colored circles using proper RGB analysis
    """
    print("Final Color Circle Detection - RGB Channel Analysis")
    print("="*55)
    
    # Load the image
    img = cv2.imread('ColorCircles.PNG')
    if img is None:
        print("Error: Could not load ColorCircles.PNG")
        return
    
    # Convert BGR to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Get RGB channels
    R = img_rgb[:, :, 0]
    G = img_rgb[:, :, 1] 
    B = img_rgb[:, :, 2]
    
    print("Channel analysis:")
    print(f"Red channel - max: {R.max()}, mean: {R.mean():.1f}")
    print(f"Green channel - max: {G.max()}, mean: {G.mean():.1f}")
    print(f"Blue channel - max: {B.max()}, mean: {B.mean():.1f}")
    
    def count_circles(mask, min_area=800):
        """Count circular objects in binary mask"""
        # Clean up the mask
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        count = 0
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > min_area:
                # Check if it's reasonably circular
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter * perimeter)
                    if circularity > 0.6:
                        count += 1
        return count, mask
    
    # RED circles: High red, low green and blue
    red_threshold = 200
    other_threshold = 100
    red_mask = (R > red_threshold) & (G < other_threshold) & (B < other_threshold)
    red_mask = red_mask.astype(np.uint8) * 255
    
    # GREEN circles: High green, low red and blue
    green_threshold = 200
    green_mask = (G > green_threshold) & (R < other_threshold) & (B < other_threshold)
    green_mask = green_mask.astype(np.uint8) * 255
    
    # YELLOW circles: High red AND green, low blue
    yellow_threshold_rg = 200
    yellow_threshold_b = 100
    yellow_mask = (R > yellow_threshold_rg) & (G > yellow_threshold_rg) & (B < yellow_threshold_b)
    yellow_mask = yellow_mask.astype(np.uint8) * 255
    
    # Count circles
    red_count, red_clean = count_circles(red_mask)
    green_count, green_clean = count_circles(green_mask)
    yellow_count, yellow_clean = count_circles(yellow_mask)
    
    # Print results in required format
    print("\n" + "="*40)
    print("RESULTS:")
    print(f"No. of yellow circles= {yellow_count}")
    print(f"No. of green circles= {green_count}")
    print(f"No. of red circles= {red_count}")
    print("="*40)
    
    # Create visualization
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    
    # Row 1: Original and RGB channels
    axes[0,0].imshow(img_rgb)
    axes[0,0].set_title('Original Image')
    axes[0,0].axis('off')
    
    axes[0,1].imshow(R, cmap='Reds')
    axes[0,1].set_title('Red Channel')
    axes[0,1].axis('off')
    
    axes[0,2].imshow(G, cmap='Greens')
    axes[0,2].set_title('Green Channel')
    axes[0,2].axis('off')
    
    axes[0,3].imshow(B, cmap='Blues')
    axes[0,3].set_title('Blue Channel (Low)')
    axes[0,3].axis('off')
    
    # Row 2: Raw masks
    axes[1,0].imshow(red_mask, cmap='gray')
    axes[1,0].set_title('Red Mask (Raw)')
    axes[1,0].axis('off')
    
    axes[1,1].imshow(green_mask, cmap='gray')
    axes[1,1].set_title('Green Mask (Raw)')
    axes[1,1].axis('off')
    
    axes[1,2].imshow(yellow_mask, cmap='gray')
    axes[1,2].set_title('Yellow Mask (Raw)')
    axes[1,2].axis('off')
    
    axes[1,3].axis('off')
    
    # Row 3: Clean masks and results
    axes[2,0].imshow(red_clean, cmap='gray')
    axes[2,0].set_title(f'Red Circles: {red_count}')
    axes[2,0].axis('off')
    
    axes[2,1].imshow(green_clean, cmap='gray')
    axes[2,1].set_title(f'Green Circles: {green_count}')
    axes[2,1].axis('off')
    
    axes[2,2].imshow(yellow_clean, cmap='gray')
    axes[2,2].set_title(f'Yellow Circles: {yellow_count}')
    axes[2,2].axis('off')
    
    # Final result
    result = img_rgb.copy()
    
    # Draw red circles
    contours, _ = cv2.findContours(red_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour) > 800:
            cv2.drawContours(result, [contour], -1, (255, 0, 0), 3)
    
    # Draw green circles  
    contours, _ = cv2.findContours(green_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour) > 800:
            cv2.drawContours(result, [contour], -1, (0, 255, 0), 3)
    
    # Draw yellow circles
    contours, _ = cv2.findContours(yellow_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour) > 800:
            cv2.drawContours(result, [contour], -1, (255, 255, 0), 3)
    
    axes[2,3].imshow(result)
    axes[2,3].set_title('Final Result')
    axes[2,3].axis('off')
    
    plt.tight_layout()
    plt.savefig('final_color_detection_result.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return red_count, green_count, yellow_count

if __name__ == "__main__":
    final_color_detection()
