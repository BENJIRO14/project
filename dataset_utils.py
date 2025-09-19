import os
import shutil
import random
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

def create_dataset_structure(base_dir='dataset'):
    """
    Create the dataset directory structure for training and testing.
    
    Args:
        base_dir: Base directory for the dataset
    
    Returns:
        Dictionary with paths to train and test directories
    """
    # Create main dataset directory if it doesn't exist
    os.makedirs(base_dir, exist_ok=True)
    
    # Create train and test directories
    train_dir = os.path.join(base_dir, 'train')
    test_dir = os.path.join(base_dir, 'test')
    
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    
    # Create directories for each class in both train and test
    class_names = [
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
    
    for class_name in class_names:
        os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
        os.makedirs(os.path.join(test_dir, class_name), exist_ok=True)
    
    return {
        'base_dir': base_dir,
        'train_dir': train_dir,
        'test_dir': test_dir,
        'class_names': class_names
    }

def split_dataset(source_dir, dataset_info, test_size=0.2, random_state=42):
    """
    Split a dataset into training and testing sets.
    
    Args:
        source_dir: Directory containing the source images
        dataset_info: Dictionary with dataset directory information
        test_size: Proportion of the dataset to include in the test split
        random_state: Random seed for reproducibility
    
    Returns:
        Dictionary with counts of images in train and test sets
    """
    # Check if source directory exists
    if not os.path.exists(source_dir):
        print(f"Source directory {source_dir} does not exist.")
        return None
    
    # Get all image files from the source directory
    image_files = []
    for root, _, files in os.walk(source_dir):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                image_files.append(os.path.join(root, file))
    
    if not image_files:
        print(f"No image files found in {source_dir}")
        return None
    
    print(f"Found {len(image_files)} image files in {source_dir}")
    
    # Split the dataset
    train_files, test_files = train_test_split(
        image_files, test_size=test_size, random_state=random_state
    )
    
    print(f"Split dataset: {len(train_files)} training images, {len(test_files)} testing images")
    
    # Copy files to their respective directories
    train_count = 0
    test_count = 0
    
    # Function to copy a file to the appropriate class directory
    def copy_file_to_class(file_path, target_dir):
        # Extract class from filename or path (this is a placeholder - adjust based on your naming convention)
        # For example, if your files are named like "class_name_001.jpg" or in directories like "class_name/001.jpg"
        
        # Try to determine class from directory structure
        dir_name = os.path.basename(os.path.dirname(file_path))
        
        # Check if the directory name is one of our classes
        if dir_name in dataset_info['class_names']:
            class_name = dir_name
        else:
            # Try to extract from filename
            filename = os.path.basename(file_path)
            for class_name in dataset_info['class_names']:
                if class_name in filename:
                    break
            else:
                # If no class is found, use a default 'unknown' class
                class_name = 'unknown'
                os.makedirs(os.path.join(target_dir, class_name), exist_ok=True)
        
        # Create target path
        target_path = os.path.join(target_dir, class_name, os.path.basename(file_path))
        
        # Copy the file
        shutil.copy2(file_path, target_path)
        return class_name
    
    # Copy training files
    for file_path in train_files:
        try:
            class_name = copy_file_to_class(file_path, dataset_info['train_dir'])
            train_count += 1
            if train_count % 100 == 0:
                print(f"Copied {train_count}/{len(train_files)} training images")
        except Exception as e:
            print(f"Error copying {file_path} to training set: {str(e)}")
    
    # Copy testing files
    for file_path in test_files:
        try:
            class_name = copy_file_to_class(file_path, dataset_info['test_dir'])
            test_count += 1
            if test_count % 100 == 0:
                print(f"Copied {test_count}/{len(test_files)} testing images")
        except Exception as e:
            print(f"Error copying {file_path} to testing set: {str(e)}")
    
    print(f"Dataset split complete: {train_count} training images, {test_count} testing images")
    
    return {
        'train_count': train_count,
        'test_count': test_count
    }

def generate_sample_images(dataset_info, num_samples=5):
    """
    Generate sample images for each class in the dataset.
    This is useful when you don't have a real dataset but need some images for testing.
    
    Args:
        dataset_info: Dictionary with dataset directory information
        num_samples: Number of sample images to generate per class
    
    Returns:
        Dictionary with counts of generated images
    """
    train_count = 0
    test_count = 0
    
    # Generate sample images for each class
    for class_name in dataset_info['class_names']:
        # Create train samples
        train_dir = os.path.join(dataset_info['train_dir'], class_name)
        for i in range(num_samples):
            # Create a simple colored image with text
            img = np.zeros((300, 300, 3), dtype=np.uint8)
            
            # Use different colors for different classes
            if 'red' in class_name:
                color = (0, 0, 255)  # Red in BGR
            elif 'yellow' in class_name:
                color = (0, 255, 255)  # Yellow in BGR
            elif 'green' in class_name:
                color = (0, 255, 0)  # Green in BGR
            else:
                # Random color for other classes
                color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
            
            # Fill the image with a lighter version of the color
            img[:] = (color[0] // 3, color[1] // 3, color[2] // 3)
            
            # Add a shape based on the class
            if 'stop' in class_name:
                # Red octagon for stop sign
                pts = np.array([[150, 50], [250, 150], [250, 250], [150, 350], [50, 250], [50, 150]], np.int32)
                pts = pts.reshape((-1, 1, 2))
                cv2.fillPoly(img, [pts], color)
            elif 'yield' in class_name:
                # Triangle for yield sign
                pts = np.array([[150, 50], [250, 250], [50, 250]], np.int32)
                pts = pts.reshape((-1, 1, 2))
                cv2.fillPoly(img, [pts], color)
            elif 'traffic_light' in class_name:
                # Rectangle for traffic light
                cv2.rectangle(img, (100, 50), (200, 250), color, -1)
                
                # Add appropriate colored circle
                if 'red' in class_name:
                    cv2.circle(img, (150, 100), 30, (0, 0, 255), -1)
                elif 'yellow' in class_name:
                    cv2.circle(img, (150, 150), 30, (0, 255, 255), -1)
                elif 'green' in class_name:
                    cv2.circle(img, (150, 200), 30, (0, 255, 0), -1)
            else:
                # Circle for other signs
                cv2.circle(img, (150, 150), 100, color, -1)
            
            # Add text with class name
            class_text = class_name.replace('_', ' ')
            font = cv2.FONT_HERSHEY_SIMPLEX
            text_size = cv2.getTextSize(class_text, font, 0.7, 2)[0]
            text_x = (img.shape[1] - text_size[0]) // 2
            cv2.putText(img, class_text, (text_x, 280), font, 0.7, (255, 255, 255), 2)
            
            # Save the image
            img_path = os.path.join(train_dir, f"{class_name}_{i+1}.jpg")
            cv2.imwrite(img_path, img)
            train_count += 1
        
        # Create test samples (fewer than train)
        test_dir = os.path.join(dataset_info['test_dir'], class_name)
        for i in range(max(1, num_samples // 2)):
            # Create a simple colored image with text (slightly different from training)
            img = np.zeros((300, 300, 3), dtype=np.uint8)
            
            # Use different colors for different classes
            if 'red' in class_name:
                color = (0, 0, 255)  # Red in BGR
            elif 'yellow' in class_name:
                color = (0, 255, 255)  # Yellow in BGR
            elif 'green' in class_name:
                color = (0, 255, 0)  # Green in BGR
            else:
                # Random color for other classes
                color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
            
            # Fill the image with a lighter version of the color
            img[:] = (color[0] // 4, color[1] // 4, color[2] // 4)
            
            # Add a shape based on the class (similar to training but slightly different)
            if 'stop' in class_name:
                # Red octagon for stop sign
                pts = np.array([[150, 50], [250, 150], [250, 250], [150, 350], [50, 250], [50, 150]], np.int32)
                pts = pts.reshape((-1, 1, 2))
                cv2.fillPoly(img, [pts], color)
            elif 'yield' in class_name:
                # Triangle for yield sign
                pts = np.array([[150, 50], [250, 250], [50, 250]], np.int32)
                pts = pts.reshape((-1, 1, 2))
                cv2.fillPoly(img, [pts], color)
            elif 'traffic_light' in class_name:
                # Rectangle for traffic light
                cv2.rectangle(img, (100, 50), (200, 250), color, -1)
                
                # Add appropriate colored circle
                if 'red' in class_name:
                    cv2.circle(img, (150, 100), 30, (0, 0, 255), -1)
                elif 'yellow' in class_name:
                    cv2.circle(img, (150, 150), 30, (0, 255, 255), -1)
                elif 'green' in class_name:
                    cv2.circle(img, (150, 200), 30, (0, 255, 0), -1)
            else:
                # Circle for other signs
                cv2.circle(img, (150, 150), 100, color, -1)
            
            # Add text with class name
            class_text = class_name.replace('_', ' ')
            font = cv2.FONT_HERSHEY_SIMPLEX
            text_size = cv2.getTextSize(class_text, font, 0.7, 2)[0]
            text_x = (img.shape[1] - text_size[0]) // 2
            cv2.putText(img, class_text, (text_x, 280), font, 0.7, (255, 255, 255), 2)
            
            # Add some noise to make it different from training
            noise = np.random.randint(0, 30, img.shape, dtype=np.uint8)
            img = cv2.add(img, noise)
            
            # Save the image
            img_path = os.path.join(test_dir, f"{class_name}_{i+1}.jpg")
            cv2.imwrite(img_path, img)
            test_count += 1
    
    print(f"Generated {train_count} training images and {test_count} testing images")
    
    return {
        'train_count': train_count,
        'test_count': test_count
    }

# If this file is run directly, create the dataset structure and generate sample images
if __name__ == "__main__":
    dataset_info = create_dataset_structure()
    generate_sample_images(dataset_info, num_samples=5)