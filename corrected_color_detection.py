"""
Corrected RGB Channel Color Circle Detection
This approach properly analyzes RGB channels to count colored circles accurately
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def rgb_circle_detection():
    """
    Detect colored circles by analyzing RGB channels with improved thresholding
    """
    print("Corrected Color Circle Detection using RGB Channel Analysis")
    print("="*60)
    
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
    
    def detect_circles_in_channel(channel, channel_name, threshold=120):
        """Detect circles in a specific color channel"""
        print(f"\nAnalyzing {channel_name} channel...")
        
        # Apply adaptive threshold to better isolate bright regions
        _, binary = cv2.threshold(channel, threshold, 255, cv2.THRESH_BINARY)
        
        # Clean up with morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        # Use HoughCircles on the binary image for better detection
        circles = cv2.HoughCircles(
            binary,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=40,  # Minimum distance between circles
            param1=50,
            param2=15,   # Lower threshold for better detection
            minRadius=20,
            maxRadius=60
        )
        
        circle_count = 0
        detected_circles = []
        
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            
            # Filter circles based on the intensity in the channel
            for (x, y, r) in circles:
                # Check if the center region is bright enough in this channel
                mask = np.zeros(channel.shape, dtype=np.uint8)
                cv2.circle(mask, (x, y), r//2, 255, -1)
                mean_intensity = cv2.mean(channel, mask=mask)[0]
                
                if mean_intensity > threshold:
                    detected_circles.append((x, y, r))
                    circle_count += 1
        
        print(f"{channel_name} channel: {circle_count} circles detected")
        return detected_circles, circle_count
    
    # Detect circles in each channel
    red_circles, red_count = detect_circles_in_channel(red_channel, "Red", 150)
    green_circles, green_count = detect_circles_in_channel(green_channel, "Green", 150)
    
    # For yellow detection, combine red and green channels
    # Yellow appears bright in both red and green channels
    yellow_channel = np.minimum(red_channel, green_channel)
    yellow_circles, yellow_count = detect_circles_in_channel(yellow_channel, "Yellow", 130)
    
    # Create result visualization
    result = img_rgb.copy()
    
    # Draw detected circles with different colors
    for (x, y, r) in red_circles:
        cv2.circle(result, (x, y), r, (255, 0, 0), 3)
        cv2.putText(result, "R", (x-8, y+5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    
    for (x, y, r) in green_circles:
        cv2.circle(result, (x, y), r, (0, 255, 0), 3)
        cv2.putText(result, "G", (x-8, y+5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    for (x, y, r) in yellow_circles:
        cv2.circle(result, (x, y), r, (255, 255, 0), 3)
        cv2.putText(result, "Y", (x-8, y+5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    # Print results in the required format
    print("\n" + "="*60)
    print("FINAL RESULTS:")
    print(f"No. of yellow circles= {yellow_count}")
    print(f"No. of green circles= {green_count}")
    print(f"No. of red circles= {red_count}")
    print("="*60)
    
    # Create comprehensive visualization
    plt.figure(figsize=(20, 12))
    
    # Original image
    plt.subplot(2, 4, 1)
    plt.imshow(img_rgb)
    plt.title('Original Image')
    plt.axis('off')
    
    # Individual RGB channels
    plt.subplot(2, 4, 2)
    plt.imshow(red_channel, cmap='Reds')
    plt.title(f'Red Channel\n{red_count} circles')
    plt.axis('off')
    
    plt.subplot(2, 4, 3)
    plt.imshow(green_channel, cmap='Greens')
    plt.title(f'Green Channel\n{green_count} circles')
    plt.axis('off')
    
    plt.subplot(2, 4, 4)
    plt.imshow(blue_channel, cmap='Blues')
    plt.title('Blue Channel')
    plt.axis('off')
    
    # Yellow channel (min of red and green)
    plt.subplot(2, 4, 5)
    plt.imshow(yellow_channel, cmap='YlOrRd')
    plt.title(f'Yellow Channel\n{yellow_count} circles')
    plt.axis('off')
    
    # Thresholded channels
    _, red_thresh = cv2.threshold(red_channel, 150, 255, cv2.THRESH_BINARY)
    plt.subplot(2, 4, 6)
    plt.imshow(red_thresh, cmap='gray')
    plt.title('Red Threshold')
    plt.axis('off')
    
    # Final result
    plt.subplot(2, 4, 7)
    plt.imshow(result)
    plt.title('Detected Circles')
    plt.axis('off')
    
    # Summary bar chart
    plt.subplot(2, 4, 8)
    colors = ['Red', 'Green', 'Yellow']
    counts = [red_count, green_count, yellow_count]
    bars = plt.bar(colors, counts, color=['red', 'green', 'gold'])
    plt.title('Circle Count Summary')
    plt.ylabel('Number of Circles')
    
    # Add count labels on bars
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                str(count), ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('corrected_rgb_color_detection.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Save the result
    result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
    cv2.imwrite('corrected_color_detection_result.png', result_bgr)
    
    return red_count, green_count, yellow_count

if __name__ == "__main__":
    rgb_circle_detection()
