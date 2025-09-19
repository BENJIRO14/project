import os
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from datetime import datetime
import uuid
import time
import logging

# Configure logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Import your detection module
try:
    from detection import TrafficSignDetector, prepare_model
    logger.info("Successfully imported detection module")
except ImportError as e:
    logger.error(f"Error importing detection module: {e}")
    # Create mock classes for testing
    class TrafficSignDetector:
        def __init__(self, *args, **kwargs):
            pass
        def detect(self, image):
            return image, []
        def process_video(self, video_path, output_path=None, show_preview=False):
            return output_path, []
    
    def prepare_model():
        pass

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join('static', 'uploads')
OUTPUT_FOLDER = os.path.join('static', 'outputs')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'mp4', 'avi', 'mov'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB

# Create directories if they don't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Initialize the detector
detector = None

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def is_video_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'mp4', 'avi', 'mov'}

@app.before_request
def setup_detector():
    global detector
    if detector is None:
        try:
            logger.info("Initializing traffic sign detector...")
            prepare_model()
            detector = TrafficSignDetector()
            logger.info("Traffic sign detector initialized successfully")
        except Exception as e:
            logger.error(f"Error initializing detector: {e}")
            # Don't raise the exception, just log it
            # We'll try to initialize again on the next request

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect():
    global detector
    try:
        if detector is None:
            setup_detector()
            if detector is None:
                return render_template('index.html', error="Detector not initialized. Please try again.")
        
        if 'file' not in request.files:
            return render_template('index.html', error="No file part in the request")
        
        file = request.files['file']
        if file.filename == '':
            return render_template('index.html', error="No file selected")
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            unique_filename = f"{uuid.uuid4()}_{filename}"
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            file.save(file_path)
            
            if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
                return render_template('index.html', error="Error saving the uploaded file. Please try again.")
            
            if is_video_file(file_path):
                output_filename = f"output_{unique_filename}"
                output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
                output_path, all_detections = detector.process_video(file_path, output_path)
                
                if output_path is None or not os.path.exists(output_path):
                    return render_template('index.html', error="Error processing the video. Please try again with a different file.")
                
                # Create a thumbnail for the video
                cap = cv2.VideoCapture(output_path)
                ret, frame = cap.read()
                cap.release()
                
                if ret:
                    thumbnail_filename = f"thumbnail_{unique_filename.rsplit('.', 1)[0]}.jpg"
                    thumbnail_path = os.path.join(app.config['OUTPUT_FOLDER'], thumbnail_filename)
                    cv2.imwrite(thumbnail_path, frame)
                    result_image = f"/static/outputs/{thumbnail_filename}"
                    video_path = f"/static/outputs/{output_filename}"
                    
                    return render_template('results.html',
                                          result_image=result_image,
                                          video_path=video_path,
                                          detections=all_detections[:10],
                                          is_video=True)
                else:
                    return render_template('index.html', error="Error creating thumbnail from processed video. Please try again.")
            else:
                # Process image file
                image = cv2.imread(file_path)
                if image is None:
                    return render_template('index.html', error="Could not process the uploaded image. Please try again with a different file.")
                
                processed_image, detections = detector.detect(image)
                output_filename = f"output_{unique_filename}"
                output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
                success = cv2.imwrite(output_path, processed_image)
                
                if not success or not os.path.exists(output_path):
                    return render_template('index.html', error="Error saving the processed image. Please try again.")
                
                result_image = f"/static/outputs/{output_filename}"
                return render_template('results.html',
                                      result_image=result_image,
                                      detections=detections,
                                      is_video=False)
        else:
            return render_template('index.html', error="File type not allowed. Please upload an image or video file.")
    except Exception as e:
        logger.error(f"Error in detect endpoint: {e}")
        import traceback
        traceback.print_exc()
        return render_template('index.html', error=f"An unexpected error occurred: {str(e)}")

@app.route('/detect_webcam', methods=['POST'])
def detect_webcam():
    global detector
    try:
        if detector is None:
            setup_detector()
            if detector is None:
                return jsonify({'error': 'Detector not initialized'}), 500
        
        if 'file' not in request.files:
            return jsonify({'error': 'No image data in the request'}), 400
        
        file = request.files['file']
        file_content = file.read()
        
        if len(file_content) == 0:
            return jsonify({'error': 'Empty image data received'}), 400
        
        # Convert bytes to numpy array
        nparr = np.frombuffer(file_content, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            # Try to save and read the file as a fallback
            filename = f"webcam_{uuid.uuid4()}.jpg"
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.seek(0)
            file.save(file_path)
            image = cv2.imread(file_path)
            if image is None:
                return jsonify({'error': 'Could not process the webcam frame'}), 400
        
        # Process the image
        processed_image, detections = detector.detect(image)
        
        # Save the processed image
        filename = f"webcam_{uuid.uuid4()}.jpg"
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], filename)
        success = cv2.imwrite(output_path, processed_image)
        
        if not success:
            return jsonify({'error': 'Error saving the processed webcam frame'}), 500
        
        result_image = f"/static/outputs/{filename}"
        
        response_data = {
            'result_image': result_image,
            'detections': detections
        }
        return jsonify(response_data)
        
    except Exception as e:
        logger.error(f"Error in detect_webcam endpoint: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f"An error occurred: {str(e)}"}), 500

@app.route('/dataset')
def dataset_page():
    return render_template('dataset.html')

@app.route('/create_dataset', methods=['POST'])
def create_dataset():
    try:
        # Import here to avoid circular imports
        from dataset_utils import create_dataset_structure, generate_sample_images
        
        dataset_info = create_dataset_structure()
        generate_samples = request.form.get('generate_samples', 'false').lower() == 'true'
        num_samples = int(request.form.get('num_samples', '5'))
        
        if generate_samples:
            result = generate_sample_images(dataset_info, num_samples=num_samples)
            return jsonify({
                'success': True,
                'message': f"Dataset created successfully with {result['train_count']} training images and {result['test_count']} testing images"
            })
        else:
            return jsonify({
                'success': True,
                'message': f"Dataset structure created successfully. Please add images to the dataset folders."
            })
    except Exception as e:
        logger.error(f"Error in create_dataset endpoint: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': f"Error creating dataset: {str(e)}"
        }), 500

@app.route('/split_dataset', methods=['POST'])
def split_dataset():
    try:
        # Import here to avoid circular imports
        from dataset_utils import create_dataset_structure, split_dataset
        
        source_dir = request.form.get('source_dir', '')
        test_size = float(request.form.get('test_size', '0.2'))
        
        if not source_dir:
            return jsonify({
                'success': False,
                'message': "Source directory is required"
            }), 400
        
        dataset_info = create_dataset_structure()
        result = split_dataset(source_dir, dataset_info, test_size=test_size)
        
        if result is None:
            return jsonify({
                'success': False,
                'message': f"No images found in {source_dir}"
            }), 400
        
        return jsonify({
            'success': True,
            'message': f"Dataset split successfully with {result['train_count']} training images and {result['test_count']} testing images"
        })
    except Exception as e:
        logger.error(f"Error in split_dataset endpoint: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': f"Error splitting dataset: {str(e)}"
        }), 500

@app.route('/retrain', methods=['POST'])
def retrain_model():
    try:
        dataset_dir = os.path.join(os.getcwd(), 'dataset')
        train_dir = os.path.join(dataset_dir, 'train')
        test_dir = os.path.join(dataset_dir, 'test')
        
        if not os.path.exists(train_dir) or not os.path.exists(test_dir):
            return jsonify({
                'success': False,
                'message': "Dataset not found. Please create a dataset first."
            }), 400
        
        train_images = sum(
            len([f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            for _, _, files in os.walk(train_dir)
        )
        test_images = sum(
            len([f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            for _, _, files in os.walk(test_dir)
        )
        
        if train_images == 0 or test_images == 0:
            return jsonify({
                'success': False,
                'message': f"Insufficient images in dataset. Found {train_images} training images and {test_images} testing images."
            }), 400
        
        return jsonify({
            'success': True,
            'message': f"Model retraining would be implemented here. Dataset contains {train_images} training images and {test_images} testing images."
        })
    except Exception as e:
        logger.error(f"Error in retrain endpoint: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': f"Error retraining model: {str(e)}"
        }), 500

if __name__ == '__main__':
    try:
        # Initialize the detector when the app starts
        logger.info("Preparing model...")
        prepare_model()
        logger.info("Model prepared successfully.")
        detector = TrafficSignDetector()
        logger.info("TrafficSignDetector initialized successfully.")
        
        # Run the app
        logger.info("Starting Flask application...")
        app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
    except Exception as e:
        logger.error(f"Error during application startup: {e}")
        import traceback
        traceback.print_exc()