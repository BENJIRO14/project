# Traffic Sign & Traffic Light Recognition Web Application

A web application for detecting and recognizing traffic signs, traffic lights, pedestrian signals, and other road markings using YOLOv8 and Flask.

## Features

- **Multiple Detection Categories**:
  - Traffic lights (Red, Yellow, Green)
  - Pedestrian signals (Walk, Don't Walk, countdown timers)
  - Bicycle traffic lights
  - Lane-use control signals (arrows, X)
  - Pedestrian crossings
  - Construction/temporary signals
  - Road signs (Stop, Yield, Speed Limit, etc.)

- **User-Friendly Interface**:
  - Upload images or videos
  - Real-time webcam detection
  - Display results with bounding boxes and confidence scores
  - Side panel showing list of detected objects with timestamps
  - Download annotated results

- **Pre-trained Model**:
  - Ready to use immediately after installation
  - No manual training required
  - High accuracy on common traffic signs and signals

- **Performance Features**:
  - FPS counter for real-time performance tracking
  - Responsive design for both desktop and mobile

## Installation

1. Clone this repository:
   ```
   git clone <repository-url>
   cd traffic-sign-recognition
   ```

2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Run the application:
   ```
   python app.py
   ```

4. Open your web browser and navigate to:
   ```
   http://127.0.0.1:5000
   ```

## Usage

### Image/Video Upload

1. Click on the "Choose File" button in the upload section
2. Select an image or video file containing traffic signs or signals
3. Click "Detect Objects" to process the file
4. View the results with bounding boxes and detection information
5. Download the annotated result using the "Download Result" button

### Webcam Detection

1. Click the "Start Webcam" button
2. Allow browser access to your webcam if prompted
3. Point your camera at traffic signs or signals
4. View real-time detection results
5. Click "Stop Webcam" when finished

## Technical Details

### Model Information

- **Architecture**: YOLOv8 (You Only Look Once version 8)
- **Training**: Pre-trained on a merged dataset of traffic signs and signals
- **Image Size**: 640x640 pixels
- **Confidence Threshold**: 0.5 (configurable)

### Detection Categories

1. **Traffic Lights**:
   - Red light
   - Yellow light
   - Green light

2. **Pedestrian Signals**:
   - Walk signal
   - Don't walk signal
   - Countdown timer

3. **Bicycle Signals**:
   - Bicycle-specific traffic lights

4. **Lane Control**:
   - Green arrows (indicating allowed turns)
   - Red X (indicating lane closure)

5. **Pedestrian Crossings**:
   - Zebra crossings
   - Sidewalk markings

6. **Road Signs**:
   - Stop signs
   - Yield signs
   - Speed limit signs
   - No entry signs
   - One way signs
   - Do not enter signs
   - No parking signs
   - Warning signs
   - Railroad crossing signs
   - School zone signs
   - Merge signs
   - Roundabout signs

7. **Construction/Temporary Signals**:
   - Roadwork lights
   - Temporary traffic control devices

## Project Structure

```
project/
├── app.py              # Flask server
├── detection.py        # YOLO model loading & inference
├── model/
│   └── traffic_signs.pt # Pre-trained YOLOv8 model
├── templates/
│   ├── index.html      # Main page template
│   ├── results.html    # Results page template
├── static/
│   ├── uploads/        # Uploaded files storage
│   ├── outputs/        # Processed outputs storage
│   ├── css/            # CSS stylesheets
│   ├── js/             # JavaScript files
├── datasets/           # Optional, for retraining
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

## Offline Usage

This application works completely offline after installation. The pre-trained model is included in the repository, so no internet connection is required for detection.

## License

[MIT License](LICENSE)

## Acknowledgements

- YOLOv8 by Ultralytics
- Flask web framework
- OpenCV for image processing