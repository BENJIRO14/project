document.addEventListener('DOMContentLoaded', function() {
    const webcamBtn = document.getElementById('webcam-btn');
    const stopWebcamBtn = document.getElementById('stop-webcam-btn');
    const webcamContainer = document.getElementById('webcam-container');
    const webcamVideo = document.getElementById('webcam');
    const webcamCanvas = document.getElementById('webcam-canvas');
    const fpsCounter = document.getElementById('fps-counter');
    const resultContainer = document.getElementById('result-container');
    const detectionList = document.getElementById('detection-list');
    const downloadBtn = document.getElementById('download-btn');
    const videoContainer = document.getElementById('video-container');
    const resultVideo = document.getElementById('result-video');

    let stream = null;
    let isWebcamActive = false;
    let lastFrameTime = 0;
    let frameCount = 0;
    let fps = 0;

    // Webcam functionality
    webcamBtn.addEventListener('click', async function() {
        try {
            stream = await navigator.mediaDevices.getUserMedia({ video: true });
            webcamVideo.srcObject = stream;
            webcamContainer.style.display = 'block';
            webcamBtn.style.display = 'none';
            stopWebcamBtn.style.display = 'inline-block';
            isWebcamActive = true;
            
            // Start processing frames
            processWebcam();
        } catch (error) {
            console.error('Error accessing webcam:', error);
            alert('Could not access webcam. Please check permissions and try again.');
        }
    });

    stopWebcamBtn.addEventListener('click', function() {
        if (stream) {
            stream.getTracks().forEach(track => track.stop());
            stream = null;
        }
        webcamContainer.style.display = 'none';
        webcamBtn.style.display = 'inline-block';
        stopWebcamBtn.style.display = 'none';
        isWebcamActive = false;
        resultContainer.innerHTML = '<p>Webcam stopped</p>';
    });

    async function processWebcam() {
        if (!isWebcamActive) return;

        const ctx = webcamCanvas.getContext('2d');
        webcamCanvas.width = webcamVideo.videoWidth;
        webcamCanvas.height = webcamVideo.videoHeight;

        // Calculate FPS
        const now = performance.now();
        if (lastFrameTime) {
            frameCount++;
            if (now - lastFrameTime >= 1000) {
                fps = frameCount;
                frameCount = 0;
                lastFrameTime = now;
                fpsCounter.textContent = `FPS: ${fps}`;
            }
        } else {
            lastFrameTime = now;
        }

        // Draw current frame to canvas
        ctx.drawImage(webcamVideo, 0, 0, webcamCanvas.width, webcamCanvas.height);

        // Send frame to server for processing every 500ms
        if (fps % 5 === 0) { // Process every 5th frame
            try {
                const blob = await new Promise(resolve => webcamCanvas.toBlob(resolve, 'image/jpeg', 0.8));
                const formData = new FormData();
                formData.append('file', blob, 'webcam-frame.jpg');

                const response = await fetch('/detect_webcam', {
                    method: 'POST',
                    body: formData
                });

                if (response.ok) {
                    const data = await response.json();
                    updateDetectionResults(data);
                }
            } catch (error) {
                console.error('Error processing webcam frame:', error);
            }
        }

        // Continue processing
        requestAnimationFrame(processWebcam);
    }

    function updateDetectionResults(data) {
        // Update result image
        if (data.result_image) {
            resultContainer.innerHTML = `
                <img src="${data.result_image}" alt="Detection Result" class="result-image">
                <p>Detection completed at ${new Date().toLocaleTimeString()}</p>
            `;
        }

        // Update detection list
        if (data.detections && data.detections.length > 0) {
            let html = `<p><strong>${data.detections.length} object(s) detected:</strong></p>`;
            data.detections.forEach(detection => {
                const className = detection.class.replace('_', '-');
                html += `
                    <div class="detection-item ${className}">
                        <h4>${detection.class.replace('_', ' ').toUpperCase()}</h4>
                        <p>Confidence: <span class="confidence-badge">${(detection.confidence * 100).toFixed(1)}%</span></p>
                        <small>Detected at ${detection.timestamp}</small>
                    </div>
                `;
            });
            detectionList.innerHTML = html;
        } else {
            detectionList.innerHTML = '<p>No objects detected</p>';
        }
    }

    // File upload handling
    const uploadForm = document.getElementById('upload-form');
    if (uploadForm) {
        uploadForm.addEventListener('submit', function(e) {
            const fileInput = document.getElementById('file-input');
            if (!fileInput.files.length) {
                e.preventDefault();
                alert('Please select a file to upload.');
                return false;
            }
            
            // Show loading state
            resultContainer.innerHTML = '<p>Processing file... Please wait.</p>';
            detectionList.innerHTML = '<p>Processing file... Please wait.</p>';
        });
    }
});