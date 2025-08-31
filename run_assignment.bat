@echo off
echo Installing required packages for Image Processing Assignment...
echo.

REM Install Python packages
pip install opencv-python numpy matplotlib scikit-image scikit-learn Pillow

echo.
echo Installation complete!
echo.
echo Running the assignment...
python simple_image_processing.py

pause
