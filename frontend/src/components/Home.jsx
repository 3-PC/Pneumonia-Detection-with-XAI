import React, { useState, useRef } from "react";
import "bootstrap/dist/css/bootstrap.min.css";
import "./Home.css";

// ---- Gemini SDK ----
import { GoogleGenAI } from "@google/genai";

const PneumoniaDetection = () => {
    // ---- State for UI Logic (Replaces getElementById) ----
    const [selectedFile, setSelectedFile] = useState(null);
    const [previewSrc, setPreviewSrc] = useState(null);
    const [fileInfo, setFileInfo] = useState({ name: "-", size: "-", type: "-", dimensions: "-" });
    
    // ---- Application State ----
    const [loading, setLoading] = useState(false);
    const [errorMsg, setErrorMsg] = useState("");
    const [successMsg, setSuccessMsg] = useState("");
    const [result, setResult] = useState(null); // Stores the backend result

    // ---- Gemini State ----
    const [ans, setAns] = useState("");
    const [question, setQuestion] = useState("");
    const [geminiAnswer, setGeminiAnswer] = useState("");
    const [combinedImage, setCombinedImage] = useState("");
    const [geminiLoading, setGeminiLoading] = useState(false);
    
    // ---- Refs ----
    const fileInputRef = useRef(null);
    const GEMINI_API_KEY = import.meta.env.VITE_GEMINI_API_KEY;

    // ---- Helper Functions ----
    const formatFileSize = (bytes) => {
        if (bytes === 0) return "0 Bytes";
        const k = 1024;
        const sizes = ["Bytes", "KB", "MB"];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + " " + sizes[i];
    };

    // ---- Handlers ----

    const handleFileSelect = (file) => {
        if (!file.type.startsWith("image/")) {
            setErrorMsg("Please select a valid image file.");
            setSuccessMsg("");
            return;
        }

        setSelectedFile(file);
        
        // Read file for preview and info
        const reader = new FileReader();
        reader.onload = (e) => {
            setPreviewSrc(e.target.result);
            
            const img = new Image();
            img.onload = function() {
                setFileInfo({
                    name: file.name,
                    size: formatFileSize(file.size),
                    type: file.type,
                    dimensions: `${this.width} × ${this.height}`
                });
            };
            img.src = e.target.result;
        };
        reader.readAsDataURL(file);

        // Reset UI state
        setResult(null);
        setErrorMsg("");
        setSuccessMsg("");
    };

    const handleUploadAreaClick = () => {
        fileInputRef.current.click();
    };

    const handleRemoveImage = (e) => {
        e.stopPropagation();
        setSelectedFile(null);
        setPreviewSrc(null);
        setResult(null);
        setCombinedImage("");
        setAns("");
        setErrorMsg("");
        setSuccessMsg("");
        if (fileInputRef.current) fileInputRef.current.value = "";
    };

    const handlePredict = async () => {
        if (!selectedFile) {
            setErrorMsg("Please select an image first.");
            return;
        }

        const formData = new FormData();
        formData.append("image", selectedFile);

        setLoading(true);
        setErrorMsg("");
        setSuccessMsg("");

        try {
            const response = await fetch("http://127.0.0.1:5000/predict", {
                method: "POST",
                body: formData
            });
            const resData = await response.json();
            
            if (response.ok) {
                setResult(resData);
                setAns(resData.result);
                if (resData.heatmap) setCombinedImage(resData.heatmap);
                setSuccessMsg("Analysis completed successfully!");
            } else {
                setErrorMsg(resData.error || "Prediction failed.");
            }
        } catch (err) {
            setErrorMsg("Network error.");
        } finally {
            setLoading(false);
        }
    };

    // ---- Exact Gemini Logic Preserved ----
    const askGemini = async () => {
        if (!combinedImage) return alert("Analyze an image first!");
        if (!question.trim()) return alert("Enter a question!");

        setGeminiLoading(true);

        const ai = new GoogleGenAI({
            apiKey: `${GEMINI_API_KEY}`,
        });

        const cleanedImage = combinedImage.replace(/^data:image\/\w+;base64,/, "");

        let attempts = 0;
        const maxAttempts = 1;

        while (attempts < maxAttempts) {
            try {
                const result = await ai.models.generateContent({
                    model: "gemini-2.5-flash",
                    contents: [
                        {
                            inlineData: {
                                mimeType: "image/png",
                                data: cleanedImage,
                            },
                        },
                        {
                            text: `Prediction: ${ans}. User question: ${question}.`,
                        },
                    ],
                });

                const finalText =
                    result?.candidates?.[0]?.content?.parts?.[0]?.text ||
                    "No valid response from Gemini.";

                setGeminiAnswer(finalText);
                setGeminiLoading(false);
                return;

            } catch (err) {
                console.error("Gemini error:", err);

                const isTransient =
                    err?.message?.includes("overloaded") ||
                    err?.message?.includes("quota") ||
                    err?.status === 503 ||
                    err?.status === 429;

                if (isTransient) {
                    attempts++;
                    if (attempts < maxAttempts) {
                        const delay = 1000 * Math.pow(2, attempts - 1);
                        await new Promise(res => setTimeout(res, delay));
                        continue;
                    }
                }

                setGeminiAnswer("Gemini is temporarily busy. Please try again in a moment.");
                setGeminiLoading(false);
                return;
            }
        }
    };

    return (
        <div className="container">
            <div className="main-container">
                <div className="header">
                    <h1><i className="fas fa-lungs"></i> Pneumonia Detection System</h1>
                    <p>Advanced AI-powered chest X-ray analysis</p>
                </div>

                <div className="info-section">
                    <h5><i className="fas fa-info-circle"></i> How it works</h5>
                    <ul>
                        <li>Upload a chest X-ray image</li>
                        <li>AI analyzes the image</li>
                        <li>Get instant results</li>
                    </ul>
                </div>

                {/* Upload Area - Hidden if previewSrc exists */}
                <div 
                    className="upload-area" 
                    id="uploadArea" 
                    style={{ display: previewSrc ? 'none' : 'block' }}
                    onDragOver={(e) => { e.preventDefault(); e.currentTarget.classList.add("dragover"); }}
                    onDragLeave={(e) => { e.currentTarget.classList.remove("dragover"); }}
                    onDrop={(e) => {
                        e.preventDefault();
                        e.currentTarget.classList.remove("dragover");
                        if (e.dataTransfer.files.length > 0) handleFileSelect(e.dataTransfer.files[0]);
                    }}
                    onClick={handleUploadAreaClick}
                >
                    <div className="upload-icon">
                        <i className="fas fa-cloud-upload-alt"></i>
                    </div>
                    <h4>Upload Chest X-ray Image</h4>
                    <p>Drag and drop your image here or click to browse</p>
                    
                    {/* The Fix: Input uses ref and stopPropagation */}
                    <input 
                        type="file" 
                        id="fileInput" 
                        className="file-input" 
                        accept="image/*" 
                        ref={fileInputRef}
                        onClick={(e) => e.stopPropagation()} 
                        onChange={(e) => e.target.files.length > 0 && handleFileSelect(e.target.files[0])}
                    />
                    
                    <button className="btn btn-upload" id="uploadBtn">
                        <i className="fas fa-folder-open"></i> Choose File
                    </button>
                </div>

                {/* Image Preview Area */}
                <div className="image-preview" id="imagePreview" style={{ display: previewSrc ? 'block' : 'none' }}>
                    <div className="preview-header">
                        <h5><i className="fas fa-image"></i> Selected Image</h5>
                        <button className="btn btn-remove" id="removeBtn" onClick={handleRemoveImage}>
                            <i className="fas fa-times"></i>
                        </button>
                    </div>

                    <div className="row">
                        <div className="col-md-6">
                            <div className="preview-container">
                                <img id="previewImg" className="preview-image" src={previewSrc || ""} />
                            </div>
                            <div className="preview-actions">
                                <button className="btn btn-change" id="changeBtn" onClick={(e) => { e.stopPropagation(); fileInputRef.current.click(); }}>
                                    <i className="fas fa-edit"></i> Change Image
                                </button>
                            </div>
                        </div>

                        <div className="col-md-6">
                            <div className="preview-info">
                                <h6><i className="fas fa-info-circle"></i> Image Information</h6>
                                <div className="info-item">
                                    <span className="info-label">File Name:</span>
                                    <span className="info-value" id="fileName">{fileInfo.name}</span>
                                </div>
                                <div className="info-item">
                                    <span className="info-label">File Size:</span>
                                    <span className="info-value" id="fileSize">{fileInfo.size}</span>
                                </div>
                                <div className="info-item">
                                    <span className="info-label">Image Type:</span>
                                    <span className="info-value" id="imageType">{fileInfo.type}</span>
                                </div>
                                <div className="info-item">
                                    <span className="info-label">Dimensions:</span>
                                    <span className="info-value" id="imageDimensions">{fileInfo.dimensions}</span>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>

                <button 
                    className="btn btn-predict" 
                    id="predictBtn" 
                    disabled={loading || !selectedFile} 
                    onClick={handlePredict}
                >
                    <i className="fas fa-brain"></i> Analyze Image
                </button>

                <div className="loading" id="loading" style={{ display: loading ? 'block' : 'none' }}>
                    <div className="spinner"></div>
                    <p>Analyzing image... Please wait</p>
                </div>

                <div className="error-message" id="errorMessage" style={{ display: errorMsg ? 'block' : 'none' }}>{errorMsg}</div>
                <div className="success-message" id="successMessage" style={{ display: successMsg ? 'block' : 'none' }}>{successMsg}</div>

                {/* Result Container */}
                <div className="result-container" id="resultContainer" style={{ display: result ? 'block' : 'none' }}>
                    <div className="result-header">
                        <div 
                            className={`result-badge ${result?.result?.includes("Pneumonia") ? "result-pneumonia" : "result-normal"}`} 
                            id="resultBadge"
                        >
                            {result?.result}
                        </div>
                        <div className="confidence-bar">
                            <div className="confidence-fill" id="confidenceFill" style={{ width: result ? `${result.confidence}%` : '0%' }}></div>
                        </div>
                        <p id="confidenceText">{result ? `Confidence: ${result.confidence.toFixed(1)}%` : ''}</p>
                    </div>

                    <div className="row">
                        <div className="col-md-4">
                            <img id="originalImage" src={previewSrc || ""} style={{ maxWidth: "100%", height: "200px" }} />
                        </div>
                        <div className="col-md-4">
                            {result?.heatmap_standalone && 
                                <img id="heatmapImage" src={"data:image/png;base64," + result.heatmap_standalone} style={{ maxWidth: "100%", height: "200px" }} />
                            }
                        </div>
                        <div className="col-md-4">
                            {result?.heatmap && 
                                <img id="overlayImage" src={"data:image/png;base64," + result.heatmap} style={{ maxWidth: "100%", height: "200px" }} />
                            }
                        </div>
                    </div>
                </div>

                {/* ---------------- Gemini Input Box ---------------- */}
                <div className="mt-4">
                    <h5>Ask a question about the X-ray:</h5>

                    <input
                        type="text"
                        className="form-control"
                        placeholder="Ask Gemini about the image..."
                        value={question}
                        onChange={(e) => setQuestion(e.target.value)}
                    />

                    <button className="btn btn-primary mt-2" onClick={askGemini}>
                        Ask AI
                    </button>

                    {geminiLoading && (
                        <div className="alert alert-warning mt-3">
                            <i className="fas fa-spinner fa-spin"></i> Asking AI...
                        </div>
                    )}

                    {geminiAnswer && (
                        <div className="alert alert-info mt-3">
                            <strong>AI Answer:</strong> {geminiAnswer}
                        </div>
                    )}
                </div>

            </div>
        </div>
    );
};

export default PneumoniaDetection;