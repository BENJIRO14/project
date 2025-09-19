// Main JavaScript for Traffic Sign & Traffic Light Recognition Web Application

document.addEventListener('DOMContentLoaded', function() {
    // DOM Elements
    const fileInput = document.getElementById('file-input');
    const uploadForm = document.getElementById('upload-form');
    const webcamBtn = document.getElementById('webcam-btn');
    const stopWebcamBtn = document.getElementById('stop-webcam-btn');
    const webcamContainer = document.getElementById('webcam-container');
    const video = document.getElementById('webcam');
    const canvas = document.getElementById('webcam-canvas');
    const fpsCounter = document.getElementById('fps-counter');
    const downloadBtn = document.getElementById('download-btn');
    const resultImage = document.getElementById('result-image');
    
    let stream = null;
    let isWebcamActive = false;
    let animationId = null;
    let lastTimestamp = 0;
    let frameCount = 0;
    
    // Initialize webcam
    if (webcamBtn) {
        webcamBtn.addEventListener('click', startWebcam);
    }
    
    if (stopWebcamBtn) {
        stopWebcamBtn.addEventListener('click', stopWebcam);
    }
    
    // Handle file uploads
    if (uploadForm) {
        uploadForm.addEventListener('submit', function(e) {
            if (fileInput.files.length === 0) {
                e.preventDefault();
                alert('Please select a file to upload');
            }
        });
    }
    
    // Handle download of results
    if (downloadBtn && resultImage) {
        downloadBtn.addEventListener('click', function() {
            const link = document.createElement('a');
            link.href = resultImage.src;
            link.download = 'detection-result.jpg';
            document.body.appendChild(link);
            link.click();
            document.body.removeChild(link);
        });
    }
    
    // Webcam functions
    async function startWebcam() {
        try {
            stream = await navigator.mediaDevices.getUserMedia({ 
                video: { 
                    width: { ideal: 1280 },
                    height: { ideal: 720 }
                } 
            });
            
            video.srcObject = stream;
            webcamContainer.style.display = 'block';
            isWebcamActive = true;
            
            // Start processing frames
            requestAnimationFrame(processFrame);
            
            // Show stop button
            if (stopWebcamBtn) {
                stopWebcamBtn.style.display = 'inline-block';
            }
            if (webcamBtn) {
                webcamBtn.style.display = 'none';
            }
        } catch (err) {
            console.error('Error accessing webcam:', err);
            alert('Error accessing webcam: ' + err.message);
        }
    }
    
    function stopWebcam() {
        if (stream) {
            const tracks = stream.getTracks();
            tracks.forEach(track => track.stop());
            video.srcObject = null;
            webcamContainer.style.display = 'none';
            isWebcamActive = false;
            
            // Stop animation frame
            if (animationId) {
                cancelAnimationFrame(animationId);
                animationId = null;
            }
            
            // Reset UI
            if (stopWebcamBtn) {
                stopWebcamBtn.style.display = 'none';
            }
            if (webcamBtn) {
                webcamBtn.style.display = 'inline-block';
            }
        }
    }
    
    function processFrame(timestamp) {
        if (!isWebcamActive) return;
        
        // Calculate FPS
        if (!lastTimestamp) {
            lastTimestamp = timestamp;
        }
        
        frameCount++;
        
        if (timestamp - lastTimestamp >= 1000) {
            const fps = Math.round((frameCount * 1000) / (timestamp - lastTimestamp));
            if (fpsCounter) {
                fpsCounter.textContent = `FPS: ${fps}`;
            }
            frameCount = 0;
            lastTimestamp = timestamp;
        }
        
        // Draw video frame to canvas
        if (canvas && video.readyState === 4) {
            const ctx = canvas.getContext('2d');
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            
            // Send frame to server for processing
            sendFrameToServer(canvas);
        }
        
        // Continue processing frames
        animationId = requestAnimationFrame(processFrame);
    }
    
    function sendFrameToServer(canvas) {
        // Convert canvas to blob and send to server
        canvas.toBlob(function(blob) {
            const formData = new FormData();
            formData.append('file', blob, 'webcam-frame.jpg');
            
            fetch('/detect_webcam', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                // Update detection panel with results
                updateDetectionPanel(data.detections);
                
                // Draw bounding boxes on canvas
                drawBoundingBoxes(canvas, data.detections);
            })
            .catch(error => {
                console.error('Error sending frame to server:', error);
            });
        }, 'image/jpeg');
    }
    
    function drawBoundingBoxes(canvas, detections) {
        if (!canvas || !detections) return;
        
        const ctx = canvas.getContext('2d');
        
        // Define colors for different classes
        const colors = {
            // Traffic Lights and Signals
            'traffic_light_red': '#e74c3c',
            'traffic_light_yellow': '#f39c12',
            'traffic_light_green': '#2ecc71',
            'pedestrian_walk': '#3498db',
            'pedestrian_dont_walk': '#9b59b6',
            'bicycle_signal': '#1abc9c',
            'lane_control_arrow': '#27ae60',
            'lane_control_x': '#c0392b',
            'crosswalk': '#f1c40f',
            'construction_signal': '#d35400',
            
            // Road Signs
            'stop_sign': '#e74c3c',
            'yield_sign': '#f39c12',
            'speed_limit_sign': '#3498db',
            'no_entry_sign': '#c0392b',
            'one_way_sign': '#9b59b6',
            'do_not_enter_sign': '#c0392b',
            'no_parking_sign': '#9b59b6',
            'warning_sign': '#f39c12',
            'railroad_crossing_sign': '#8b4513',
            'school_zone_sign': '#f1c40f',
            'merge_sign': '#3498db',
            'roundabout_sign': '#f39c12'
        };
        
        // Draw each detection
        detections.forEach(detection => {
            const [x1, y1, x2, y2] = detection.bbox;
            const label = detection.class;
            const confidence = detection.confidence;
            
            // Select color based on class or use default
            const color = colors[label] || '#3498db';
            
            // Draw bounding box
            ctx.strokeStyle = color;
            ctx.lineWidth = 3;
            ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
            
            // Draw background for label
            ctx.fillStyle = color;
            const textWidth = ctx.measureText(`${label} ${(confidence * 100).toFixed(1)}%`).width;
            ctx.fillRect(x1, y1 - 25, textWidth + 10, 25);
            
            // Draw label text
            ctx.fillStyle = '#ffffff';
            ctx.font = '16px Arial';
            ctx.fillText(`${label} ${(confidence * 100).toFixed(1)}%`, x1 + 5, y1 - 7);
        });
    }
    
    function updateDetectionPanel(detections) {
        const detectionPanel = document.getElementById('detection-list');
        if (!detectionPanel || !detections) return;
        
        // Clear previous detections
        detectionPanel.innerHTML = '';
        
        // Add each detection to the panel
        detections.forEach((detection, index) => {
            const detectionItem = document.createElement('div');
            detectionItem.className = `detection-item ${getDetectionClass(detection.class)}`;
            
            const timestamp = new Date().toLocaleTimeString();
            
            detectionItem.innerHTML = `
                <h4>${formatClassName(detection.class)}</h4>
                <p>Confidence: <span class="confidence-badge">${(detection.confidence * 100).toFixed(1)}%</span></p>
                <small>Detected at ${timestamp}</small>
            `;
            
            detectionPanel.appendChild(detectionItem);
        });
    }
    
    function getDetectionClass(className) {
        if (className.includes('traffic_light')) return 'traffic-light';
        if (className.includes('pedestrian')) return 'pedestrian';
        if (className.includes('bicycle')) return 'bicycle';
        if (className.includes('sign')) return 'road-sign';
        return '';
    }
    
    function formatClassName(className) {
        return className
            .split('_')
            .map(word => word.charAt(0).toUpperCase() + word.slice(1))
            .join(' ');
    }
});