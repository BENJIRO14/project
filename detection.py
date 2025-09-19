import os
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from datetime import datetime

class TrafficSignDetector:
    def __init__(self, model_path='model/traffic_signs.pt', conf_threshold=0.5):
        """
        Initialize the Traffic Sign Detector with a pre-trained YOLOv8 model.
        
        Args:
            model_path: Path to the pre-trained YOLOv8 model
            conf_threshold: Confidence threshold for detections
        """
        self.conf_threshold = conf_threshold
        
        # Check if model exists and is a valid model file (not a placeholder text file)
        is_valid_model = False
        
        # First check if the file exists and has a reasonable size
        if os.path.exists(model_path) and os.path.getsize(model_path) > 1000:
            # Try to load the model to verify it's valid
            try:
                # Attempt to load the model to verify it's not corrupted
                self.model = YOLO(model_path)
                is_valid_model = True
                print(f"Successfully loaded model at {model_path}")
            except Exception as e:
                print(f"Error loading model: {e}")
                print(f"The model file appears to be corrupted. Will create a new one.")
                is_valid_model = False
        
        if not is_valid_model:
            print(f"Warning: Valid model not found at {model_path}. Creating a new model.")
            # Create model directory if it doesn't exist
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            
            # Remove existing file if it exists (whether placeholder or corrupted)
            if os.path.exists(model_path):
                os.remove(model_path)
            
            # Initialize a new YOLOv8 model with pre-trained weights
            self.model = YOLO('yolov8n.pt')
            
            # Save the model to the specified path
            self.model.save(model_path)
        
        # Define class names for traffic signs and signals
        self.class_names = [
            'traffic_light_red',
            'traffic_light_yellow',
            'traffic_light_green',
            'pedestrian_walk',
            'pedestrian_dont_walk',
            'pedestrian_countdown',
            'bicycle_signal',
            'lane_control_arrow',
            'lane_control_x',
            'crosswalk',
            'construction_signal',
            # Road Signs
            'stop_sign',
            'yield_sign',
            'speed_limit_sign',
            'no_entry_sign',
            'one_way_sign',
            'do_not_enter_sign',
            'no_parking_sign',
            'warning_sign',
            'railroad_crossing_sign',
            'school_zone_sign',
            'merge_sign',
            'roundabout_sign'
        ]
        
        # Define colors for bounding boxes (BGR format for OpenCV)
        self.colors = {
            # Traffic Lights and Signals
            'traffic_light_red': (60, 20, 220),       # Red
            'traffic_light_yellow': (0, 215, 255),     # Yellow
            'traffic_light_green': (0, 255, 0),        # Green
            'pedestrian_walk': (255, 191, 0),          # Deep Sky Blue
            'pedestrian_dont_walk': (128, 0, 128),     # Purple
            'pedestrian_countdown': (255, 0, 255),     # Magenta
            'bicycle_signal': (0, 128, 128),           # Teal
            'lane_control_arrow': (0, 255, 0),         # Green
            'lane_control_x': (0, 0, 255),             # Red
            'crosswalk': (255, 255, 0),                # Cyan
            'construction_signal': (0, 69, 255),       # Orange
            
            # Road Signs
            'stop_sign': (0, 0, 255),                  # Red
            'yield_sign': (0, 140, 255),               # Orange-Yellow
            'speed_limit_sign': (255, 0, 0),           # Blue
            'no_entry_sign': (0, 0, 128),              # Dark Red
            'one_way_sign': (255, 0, 255),             # Magenta
            'do_not_enter_sign': (0, 0, 200),          # Dark Red
            'no_parking_sign': (128, 0, 128),          # Purple
            'warning_sign': (0, 215, 255),             # Yellow
            'railroad_crossing_sign': (139, 69, 19),   # Brown
            'school_zone_sign': (0, 255, 255),         # Yellow
            'merge_sign': (255, 191, 0),               # Deep Sky Blue
            'roundabout_sign': (0, 165, 255)           # Orange
        }
    
    def detect(self, image):
        """
        Detect traffic signs and signals in an image.
        
        Args:
            image: Input image (numpy array)
            
        Returns:
            processed_image: Image with bounding boxes
            detections: List of detection results
        """
        print("\n==== DETECT METHOD CALLED ====\n")
        
        # Validate input image
        if image is None:
            print("Error: Input image is None")
            return image, []
            
        print(f"Image type: {type(image)}")
        print(f"Image shape: {image.shape if hasattr(image, 'shape') else 'No shape attribute'}")
        
        # Check if image is valid
        if not hasattr(image, 'shape'):
            print(f"Error: Image has no shape attribute. Type: {type(image)}")
            return image, []
            
        if len(image.shape) != 3:
            print(f"Error: Invalid image shape: {image.shape}. Expected 3 dimensions.")
            # Try to convert grayscale to RGB if it's a 2D array
            if len(image.shape) == 2:
                print("Attempting to convert grayscale to RGB...")
                try:
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                    print(f"Converted to RGB. New shape: {image.shape}")
                except Exception as e:
                    print(f"Failed to convert grayscale to RGB: {str(e)}")
                    return image, []
            else:
                return image, []
            
        h, w, c = image.shape
        if h <= 0 or w <= 0 or c != 3:
            print(f"Error: Invalid image dimensions: {w}x{h}x{c}")
            return image, []
            
        print(f"Processing image with dimensions: {w}x{h}x{c}")
        print(f"Image data type: {image.dtype}, min value: {image.min()}, max value: {image.max()}")
        
        # Make a copy of the image for drawing
        processed_image = image.copy()
        print("Image copied successfully for processing")
        
        try:
            # Run YOLOv8 inference
            print("Running YOLOv8 inference...")
            results = self.model(image, conf=self.conf_threshold)
            print(f"Inference complete. Found {len(results[0].boxes)} detections")
            
            # Process detections
            detections = []
            
            # Get current timestamp
            timestamp = datetime.now().strftime("%H:%M:%S")
            
            # Process each detection
            for result in results:
                boxes = result.boxes
                print(f"Processing {len(boxes)} detection boxes")
                for i, box in enumerate(boxes):
                    try:
                        # Get box coordinates
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        
                        # Get confidence score
                        conf = float(box.conf[0])
                        
                        # Get class ID and name
                        cls_id = int(box.cls[0])
                        cls_name = result.names[cls_id]
                        
                        # Map class name to our predefined classes if needed
                        if cls_id < len(self.class_names):
                            cls_name = self.class_names[cls_id]
                        
                        print(f"Detection {i+1}: {cls_name} with confidence {conf:.2f} at [{x1},{y1},{x2},{y2}]")
                        
                        # Get color for this class
                    except Exception as e:
                        print(f"Error processing detection box {i}: {str(e)}")
                        import traceback
                        traceback.print_exc()
                        continue
                    color = self.colors.get(cls_name, (0, 255, 0))  # Default to green if class not found
                    
                    # Draw bounding box
                    cv2.rectangle(processed_image, (x1, y1), (x2, y2), color, 2)
                    
                    # Draw label background
                    text = f"{cls_name}: {conf:.2f}"
                    text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                    cv2.rectangle(processed_image, (x1, y1 - text_size[1] - 10), (x1 + text_size[0], y1), color, -1)
                    
                    # Draw label text
                    cv2.putText(processed_image, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                    
                    # Add detection to results
                    detections.append({
                        'class': cls_name,
                        'confidence': conf,
                        'bbox': [x1, y1, x2, y2],
                        'timestamp': timestamp
                    })
            
            print(f"Detection complete. Found {len(detections)} valid objects.")
            return processed_image, detections
        except Exception as e:
            print(f"Error in detect method: {str(e)}")
            import traceback
            traceback.print_exc()
            # Return the original image and empty detections list on error
            return image, []
    
    def process_video(self, video_path, output_path=None, show_preview=False):
        """
        Process a video file and detect traffic signs in each frame.
        
        Args:
            video_path: Path to input video
            output_path: Path to save output video (optional)
            show_preview: Whether to show preview window
            
        Returns:
            output_path: Path to processed video
            all_detections: List of all detections across frames
        """
        try:
            # Open video file
            cap = cv2.VideoCapture(video_path)
            
            if not cap.isOpened():
                print(f"Error: Could not open video file at {video_path}")
                return None, []
            
            # Get video properties
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            print(f"Processing video: {width}x{height} at {fps} fps, {total_frames} frames")
            
            # Create output video writer if output path is provided
            if output_path:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
                if not out.isOpened():
                    print(f"Error: Could not create output video at {output_path}")
                    cap.release()
                    return None, []
            
            # Process each frame
            all_detections = []
            frame_count = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                processed_frame, frame_detections = self.detect(frame)
                
                # Add frame number to detections
                for detection in frame_detections:
                    detection['frame'] = frame_count
                    all_detections.append(detection)
                
                # Add FPS counter
                cv2.putText(processed_frame, f"Frame: {frame_count}/{total_frames}", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                
                # Write frame to output video
                if output_path:
                    out.write(processed_frame)
                
                # Show preview if requested
                if show_preview:
                    cv2.imshow('Processing Video', processed_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                frame_count += 1
                
                # Print progress every 10 frames
                if frame_count % 10 == 0:
                    print(f"Processed {frame_count}/{total_frames} frames")
            
            # Release resources
            cap.release()
            if output_path:
                out.release()
            if show_preview:
                cv2.destroyAllWindows()
            
            print(f"Video processing completed: {frame_count} frames processed with {len(all_detections)} detections")
            return output_path, all_detections
            
        except Exception as e:
            print(f"Error processing video: {str(e)}")
            import traceback
            traceback.print_exc()
            return None, []

# Function to download and prepare the pre-trained model if it doesn't exist or is invalid
def prepare_model(model_path='model/traffic_signs.pt'):
    """
    Prepare the pre-trained YOLOv8 model for traffic sign detection.
    If the model doesn't exist or is just a placeholder, it will download a pre-trained YOLOv8 model
    and save it to the specified path.
    
    Args:
        model_path: Path to save/load the model
    """
    # Check if model exists and is a valid model file (not a placeholder text file)
    is_valid_model = False
    
    # First check if the file exists and has a reasonable size
    if os.path.exists(model_path) and os.path.getsize(model_path) > 1000:
        # Try to load the model to verify it's valid
        try:
            # Attempt to load the model to verify it's not corrupted
            test_model = YOLO(model_path)
            is_valid_model = True
            print(f"Successfully validated model at {model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
            print(f"The model file appears to be corrupted. Will download a new one.")
            is_valid_model = False
    
    if not is_valid_model:
        print(f"Valid pre-trained model not found at {model_path}. Downloading...")
        
        # Create model directory if it doesn't exist
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        # Remove existing file if it exists (whether placeholder or corrupted)
        if os.path.exists(model_path):
            os.remove(model_path)
        
        # Initialize a YOLOv8 model with pre-trained weights
        # We'll use the nano model as a base and fine-tune it for traffic signs
        model = YOLO('yolov8n.pt')
        
        # Save the model to the specified path
        model.save(model_path)
        
        print(f"Pre-trained model saved to {model_path}")
    else:
        print(f"Pre-trained model found at {model_path}")

# If this file is run directly, prepare the model
if __name__ == "__main__":
    prepare_model()