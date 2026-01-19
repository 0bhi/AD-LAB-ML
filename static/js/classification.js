/**
 * ML Lab - Classification Page JavaScript
 */

document.addEventListener('DOMContentLoaded', () => {
    // Elements
    const uploadArea = document.getElementById('uploadArea');
    const uploadPlaceholder = document.getElementById('uploadPlaceholder');
    const previewContainer = document.getElementById('previewContainer');
    const imagePreview = document.getElementById('imagePreview');
    const imageInput = document.getElementById('imageInput');
    const removeBtn = document.getElementById('removeBtn');
    const classifyBtn = document.getElementById('classifyBtn');
    const modelBtns = document.querySelectorAll('.model-btn');
    const resultsPlaceholder = document.getElementById('resultsPlaceholder');
    const resultsContent = document.getElementById('resultsContent');
    const singleResult = document.getElementById('singleResult');
    const allResults = document.getElementById('allResults');

    let selectedFile = null;
    let selectedModel = 'svm';

    // Upload Area Click
    uploadArea.addEventListener('click', () => {
        if (!selectedFile) {
            imageInput.click();
        }
    });

    // File Input Change
    imageInput.addEventListener('change', (e) => {
        handleFile(e.target.files[0]);
    });

    // Drag and Drop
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
        const file = e.dataTransfer.files[0];
        if (file && file.type.startsWith('image/')) {
            handleFile(file);
        }
    });

    // Handle File
    function handleFile(file) {
        if (!file) return;

        selectedFile = file;
        const reader = new FileReader();

        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            uploadPlaceholder.style.display = 'none';
            previewContainer.style.display = 'block';
            classifyBtn.disabled = false;
        };

        reader.readAsDataURL(file);
    }

    // Remove Image
    removeBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        selectedFile = null;
        imageInput.value = '';
        imagePreview.src = '';
        uploadPlaceholder.style.display = 'flex';
        previewContainer.style.display = 'none';
        classifyBtn.disabled = true;
        hideResults();
    });

    // Model Selection
    modelBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            modelBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            selectedModel = btn.dataset.model;
        });
    });

    // Classify Button
    classifyBtn.addEventListener('click', async () => {
        if (!selectedFile) return;

        // Show loading
        const btnText = classifyBtn.querySelector('.btn-text');
        const btnLoader = classifyBtn.querySelector('.btn-loader');
        btnText.textContent = 'Classifying...';
        btnLoader.style.display = 'block';
        classifyBtn.disabled = true;

        try {
            const formData = new FormData();
            formData.append('image', selectedFile);
            formData.append('model', selectedModel);

            const response = await fetch('/api/classification/predict', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (data.error) {
                alert('Error: ' + data.error);
                return;
            }

            if (selectedModel === 'all') {
                showAllResults(data.results);
            } else {
                showSingleResult(data.result);
            }

        } catch (error) {
            console.error('Error:', error);
            alert('An error occurred while classifying the image.');
        } finally {
            btnText.textContent = 'Classify Image';
            btnLoader.style.display = 'none';
            classifyBtn.disabled = false;
        }
    });

    // Show Single Result
    function showSingleResult(result) {
        resultsPlaceholder.style.display = 'none';
        resultsContent.style.display = 'block';
        singleResult.style.display = 'flex';
        allResults.style.display = 'none';

        const resultAnimal = document.getElementById('resultAnimal');
        const resultClass = document.getElementById('resultClass');
        const confidenceFill = document.getElementById('confidenceFill');
        const confidenceValue = document.getElementById('confidenceValue');
        const resultModel = document.getElementById('resultModel');

        resultAnimal.textContent = result.class_name === 'Cat' ? '🐱' : '🐶';
        resultClass.textContent = result.class_name;
        confidenceFill.style.width = `${result.confidence}%`;
        confidenceValue.textContent = `${result.confidence}%`;
        resultModel.textContent = `Model: ${formatModelName(result.model)}`;

        // Add animation
        singleResult.classList.add('fade-in');
    }

    // Show All Results
    function showAllResults(results) {
        resultsPlaceholder.style.display = 'none';
        resultsContent.style.display = 'block';
        singleResult.style.display = 'none';
        allResults.style.display = 'block';

        const resultsGrid = document.getElementById('resultsGrid');
        resultsGrid.innerHTML = '';

        for (const [modelName, result] of Object.entries(results)) {
            if (result.error) continue;

            const item = document.createElement('div');
            item.className = 'result-item fade-in';
            item.innerHTML = `
                <div class="result-item-model">${formatModelName(modelName)}</div>
                <div class="result-item-class">
                    ${result.class_name === 'Cat' ? '🐱' : '🐶'} ${result.class_name}
                </div>
                <div class="result-item-confidence">${result.confidence}%</div>
            `;
            resultsGrid.appendChild(item);
        }
    }

    // Hide Results
    function hideResults() {
        resultsPlaceholder.style.display = 'block';
        resultsContent.style.display = 'none';
    }

    // Format Model Name
    function formatModelName(name) {
        const names = {
            'svm': 'SVM',
            'random_forest': 'Random Forest',
            'logistic_regression': 'Logistic Regression',
            'cnn': 'CNN',
            'kmeans': 'K-means'
        };
        return names[name] || name;
    }
});

