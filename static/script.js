         const uploadArea = document.getElementById('uploadArea');
         const fileInput = document.getElementById('fileInput');
         const uploadBtn = document.getElementById('uploadBtn');
         const previewImg = document.getElementById('previewImg');
         const imagePreview = document.getElementById('imagePreview');
         const removeBtn = document.getElementById('removeBtn');
         const changeBtn = document.getElementById('changeBtn');
         const predictBtn = document.getElementById('predictBtn');
         const loading = document.getElementById('loading');
         const resultContainer = document.getElementById('resultContainer');
         const errorMessage = document.getElementById('errorMessage');
         const successMessage = document.getElementById('successMessage');
         
         let selectedFile = null;
         
         // Drag and drop functionality
         uploadArea.addEventListener('dragover', (e) => {
             e.preventDefault();
             uploadArea.classList.add('dragover');
         });
         
         uploadArea.addEventListener('dragleave', () => {
             uploadArea.classList.remove('dragover');
         });
         
         uploadArea.addEventListener('drop', (e) => {
             e.preventDefault();
             uploadArea.classList.remove('dragover');
             const files = e.dataTransfer.files;
             if (files.length > 0) {
                 handleFileSelect(files[0]);
             }
         });
         
         // Handle upload area click (but not button clicks)
         uploadArea.addEventListener('click', (e) => {
             // Only trigger if not clicking on the button
             if (e.target.tagName !== 'BUTTON' && e.target.tagName !== 'I') {
                 fileInput.click();
             }
         });
         
         // Handle upload button click
         uploadBtn.addEventListener('click', (e) => {
             e.preventDefault();
             e.stopPropagation();
             fileInput.click();
         });
         
         // Handle remove button
         removeBtn.addEventListener('click', (e) => {
             e.preventDefault();
             e.stopPropagation();
             removeImage();
         });
         
         // Handle change button
         changeBtn.addEventListener('click', (e) => {
             e.preventDefault();
             e.stopPropagation();
             changeImage();
         });
         
         fileInput.addEventListener('change', (e) => {
             if (e.target.files.length > 0) {
                 handleFileSelect(e.target.files[0]);
             }
         });
         
         function handleFileSelect(file) {
             if (!file.type.startsWith('image/')) {
                 showError('Please select a valid image file.');
                 return;
             }
             
             selectedFile = file;
             const reader = new FileReader();
             reader.onload = (e) => {
                 previewImg.src = e.target.result;
                 imagePreview.style.display = 'block';
                 uploadArea.style.display = 'none'; // Hide upload area
                 predictBtn.disabled = false;
                 
                 // Update image information
                 updateImageInfo(file);
                 
                 // Clear previous results when new image is selected
                 resultContainer.style.display = 'none';
                 hideMessages();
             };
             reader.readAsDataURL(file);
         }
         
         function updateImageInfo(file) {
             // Update file information
             document.getElementById('fileName').textContent = file.name;
             document.getElementById('fileSize').textContent = formatFileSize(file.size);
             document.getElementById('imageType').textContent = file.type;
             
             // Get image dimensions
             const img = new Image();
             img.onload = function() {
                 document.getElementById('imageDimensions').textContent = `${this.width} × ${this.height}`;
             };
             img.src = URL.createObjectURL(file);
         }
         
         function formatFileSize(bytes) {
             if (bytes === 0) return '0 Bytes';
             const k = 1024;
             const sizes = ['Bytes', 'KB', 'MB', 'GB'];
             const i = Math.floor(Math.log(bytes) / Math.log(k));
             return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
         }
         
         function removeImage() {
             selectedFile = null;
             imagePreview.style.display = 'none';
             uploadArea.style.display = 'block'; // Show upload area
             predictBtn.disabled = true;
             resultContainer.style.display = 'none';
             fileInput.value = ''; // Clear file input
             hideMessages();
         }
         
         function changeImage() {
             fileInput.click();
         }
        
        predictBtn.addEventListener('click', async () => {
            if (!selectedFile) {
                showError('Please select an image first.');
                return;
            }
            
            const formData = new FormData();
            formData.append('image', selectedFile);
            
            showLoading();
            hideMessages();
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    body: formData
                });
                
                const result = await response.json();
                
                if (response.ok) {
                    displayResults(result);
                    showSuccess('Analysis completed successfully!');
                } else {
                    showError(result.error || 'Prediction failed. Please try again.');
                }
            } catch (error) {
                showError('Network error. Please check your connection and try again.');
            } finally {
                hideLoading();
            }
        });
        
        function displayResults(result) {
            const resultBadge = document.getElementById('resultBadge');
            const confidenceFill = document.getElementById('confidenceFill');
            const confidenceText = document.getElementById('confidenceText');
            const originalImage = document.getElementById('originalImage');
            const heatmapImage = document.getElementById('heatmapImage');
            const overlayImage = document.getElementById('overlayImage');
            
            // Set result badge
            resultBadge.textContent = result.result;
            resultBadge.className = 'result-badge ' + (result.result.includes('Pneumonia') ? 'result-pneumonia' : 'result-normal');
            
            // Set confidence bar
            confidenceFill.style.width = result.confidence + '%';
            confidenceFill.className = 'confidence-fill ' + (result.result.includes('Pneumonia') ? 'confidence-pneumonia' : 'confidence-normal');
            confidenceText.textContent = `Confidence: ${result.confidence.toFixed(1)}%`;
            
            // Set images
            originalImage.src = previewImg.src;
            
            if (result.heatmap_standalone) {
                heatmapImage.src = 'data:image/png;base64,' + result.heatmap_standalone;
            }
            
            if (result.heatmap) {
                overlayImage.src = 'data:image/png;base64,' + result.heatmap;
            }
            
            resultContainer.style.display = 'block';
        }
        
        function showLoading() {
            loading.style.display = 'block';
            predictBtn.disabled = true;
        }
        
        function hideLoading() {
            loading.style.display = 'none';
            predictBtn.disabled = false;
        }
        
        function showError(message) {
            errorMessage.textContent = message;
            errorMessage.style.display = 'block';
            successMessage.style.display = 'none';
        }
        
        function showSuccess(message) {
            successMessage.textContent = message;
            successMessage.style.display = 'block';
            errorMessage.style.display = 'none';
        }
        
        function hideMessages() {
            errorMessage.style.display = 'none';
            successMessage.style.display = 'none';
        }