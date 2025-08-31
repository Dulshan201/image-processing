# Image Processing Assignment

A comprehensive Python-based image processing project that demonstrates various computer vision techniques including coin detection, color circle detection, and parking space analysis.

## Features

### 🪙 Coin Detection and Counting
- Uses HoughCircles algorithm for circular object detection
- Automatically counts coins in images
- Provides visual feedback with detected circles highlighted

### 🎨 Color Circle Detection (RGB Channel Analysis)
- Detects and counts colored circles (red, green, yellow) using RGB channel separation
- Properly distinguishes between yellow and green circles
- Provides accurate counting with color-specific masks

### 🚗 Parking Space Analysis
- Analyzes parking lot images to detect occupied spaces
- Uses background subtraction and contour analysis
- Provides occupancy statistics for multiple parking scenarios

### 🔍 Edge Detection Demonstration
- Showcases various edge detection techniques
- Compares different algorithms and their results

## Requirements

```
opencv-python==4.12.0.88
matplotlib==3.10.6
numpy==2.2.6
```

## Installation

1. Clone this repository:
```bash
git clone https://github.com/yourusername/image-processing.git
cd image-processing
```

2. Install required packages:
```bash
pip install opencv-python matplotlib numpy
```

## Project Structure
```
image-processing/
├── README.md
├── requirements.txt
├── simple_image_processing.py          # Main script with all tasks
├── correct_color_detection.py          # Refined color detection
├── assignment2_image_processing.py     # Alternative implementation
├── coins.png                           # Coin detection test image
├── ColorCircles.PNG                    # Color circle test image
├── Car parking images/                 # Parking lot test images
│   ├── Parking1.jpg
│   ├── Parking2.jpg
│   └── ...
└── results/                            # Generated output images
    ├── coin_detection_result.png
    ├── correct_color_detection.png
    └── parking_analysis_results.png
```

## Usage

### Run All Tasks
```bash
python3.13 simple_image_processing.py
```

### Run Individual Tasks

#### Coin Detection
```bash
python3.13 -c "from simple_image_processing import coin_counting; coin_counting()"
```

#### Color Circle Detection (Corrected Version)
```bash
python3.13 correct_color_detection.py
```

#### Parking Analysis
```bash
python3.13 -c "from simple_image_processing import parking_analysis; parking_analysis()"
```

## Results

### 🪙 Coin Detection
- **Detected Coins**: 10 coins
- **Method**: HoughCircles with optimized parameters
- **Accuracy**: High precision with minimal false positives

### 🎨 Color Circle Detection
- **Yellow Circles**: 3
- **Green Circles**: 7  
- **Red Circles**: 4
- **Method**: RGB channel analysis with proper color separation
- **Key Feature**: Correctly distinguishes yellow from green circles

### 🚗 Parking Space Analysis
- **Parking1.jpg**: 5 occupied spaces
- **Parking2.jpg**: 1 occupied space
- **Parking3.jpg**: 6 occupied spaces
- **Parking4.jpg**: 1 occupied space
- **Method**: Background subtraction and contour analysis

## Technical Implementation

### Color Detection Algorithm
The color detection uses a sophisticated RGB channel analysis:

1. **Yellow Detection**: High red AND green values, low blue
2. **Red Detection**: High red, low green and blue
3. **Green Detection**: High green, low red and blue (excluding yellow regions)

### Key Parameters
- **Coin Detection**: 
  - `minDist=30`, `param1=50`, `param2=30`
  - `minRadius=15`, `maxRadius=50`
- **Color Detection**:
  - Yellow threshold: R>200, G>200, B<80
  - Red threshold: R>200, G<50, B<50
  - Green threshold: G>120, R<120, B<120

## Output Examples

All results are automatically saved as PNG files:
- `coin_detection_result.png` - Coin detection visualization
- `correct_color_detection.png` - Color circle analysis
- `parking_analysis_results.png` - Parking space analysis

## Contributing

Feel free to fork this project and submit pull requests for improvements.

## License

This project is open source and available under the MIT License.

## Author

Created as part of an image processing assignment demonstrating practical computer vision applications.

### Task 6: Color Space Analysis (in comprehensive version)
- RGB, HSV, and LAB color space conversions
- Individual channel analysis
- Color space comparison

## Installation and Setup

### Method 1: Automatic Setup
Run the setup script to install all dependencies:
```bash
python setup.py
```

### Method 2: Manual Installation
Install required packages manually:
```bash
pip install -r requirements.txt
```

Or install individually:
```bash
pip install opencv-python numpy matplotlib scikit-image scikit-learn Pillow
```

### Method 3: Windows Batch Script
Double-click `run_assignment.bat` or run:
```cmd
run_assignment.bat
```

## Running the Assignment

### Simple Version (Recommended)
```bash
python simple_image_processing.py
```

### Comprehensive Version
```bash
python assignment2_image_processing.py
```

## Expected Outputs

The scripts will generate several output files:
- `coins_detected.png` - Coin detection results
- `color_detection_result.png` - Color detection results
- `parking_analysis_results.png` - Parking space analysis
- `edge_detection_comparison.png` - Edge detection comparison

## Requirements

### Software Requirements
- Python 3.7 or higher
- OpenCV (cv2)
- NumPy
- Matplotlib
- Scikit-image
- Scikit-learn
- Pillow

### Hardware Requirements
- Any modern computer capable of running Python
- Sufficient memory for image processing (2GB+ recommended)

## Image Processing Techniques Used

1. **Image Preprocessing**
   - Grayscale conversion
   - Gaussian blur for noise reduction
   - Histogram equalization

2. **Feature Detection**
   - HoughCircles for circular object detection
   - Contour detection and analysis
   - Color space transformations

3. **Morphological Operations**
   - Erosion and dilation
   - Opening and closing
   - Noise removal

4. **Edge Detection**
   - Canny edge detector
   - Sobel operators
   - Laplacian edge detection

5. **Color Analysis**
   - HSV color space for robust color detection
   - Color range thresholding
   - Multi-channel analysis

## Troubleshooting

### Common Issues

1. **Import Error: cv2 not found**
   - Solution: Install OpenCV using `pip install opencv-python`

2. **Image not found errors**
   - Ensure all image files are in the correct directory
   - Check file names match exactly (case-sensitive)

3. **Memory errors with large images**
   - Reduce image size or close other applications
   - Process images one at a time

4. **Display issues**
   - Make sure matplotlib backend is properly configured
   - Try running in different environment (Jupyter, IDE, terminal)

### Performance Tips
- Close matplotlib windows between runs to free memory
- Use smaller image sizes for faster processing
- Run individual tasks separately for debugging

## Assignment Objectives Met

✅ **Image Loading and Display**: Successfully loads and displays various image formats  
✅ **Geometric Shape Detection**: Implements circle detection using HoughCircles  
✅ **Color Analysis**: Detects and classifies colors in images  
✅ **Motion/Change Detection**: Compares images to detect parking occupancy  
✅ **Edge Detection**: Implements multiple edge detection algorithms  
✅ **Morphological Processing**: Applies various morphological operations  
✅ **Noise Reduction**: Uses filtering techniques for cleaner results  
✅ **Quantitative Analysis**: Provides numerical results (counts, measurements)  

## Additional Features

- **Interactive Menu**: Choose specific tasks to run
- **Error Handling**: Robust error checking and user feedback
- **Multiple Output Formats**: Saves results as images and displays interactively
- **Modular Design**: Easy to extend with additional tasks
- **Documentation**: Comprehensive comments and explanations

## Future Enhancements

Potential improvements that could be added:
- Machine learning-based object detection
- Real-time video processing
- Advanced color clustering algorithms
- Template matching for specific object recognition
- Statistical analysis of detected features

## Author Notes

This assignment demonstrates fundamental image processing concepts using OpenCV and Python. The code is designed to be educational, showing step-by-step image processing workflows with clear explanations and visual results.

For questions or issues, please refer to the code comments or consult OpenCV documentation at https://docs.opencv.org/
