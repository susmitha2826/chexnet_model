from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import io
import cv2
from typing import Dict, List, Any
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Chest X-Ray Analysis API",
    description="AI-powered chest X-ray analysis for fractures, implants, and abnormalities",
    version="1.0.0"
)

# Response models
class AnalysisResult(BaseModel):
    timestamp: str
    confidence_score: float
    findings: Dict[str, Any]
    recommendations: List[str]
    
class ChestAnalysisResponse(BaseModel):
    status: str
    general_analysis: AnalysisResult
    fracture_analysis: AnalysisResult  
    implant_analysis: AnalysisResult
    summary: Dict[str, Any]

# Global variables for models (load once at startup)
chest_model = None
fracture_model = None
implant_model = None

# Image preprocessing pipeline
def preprocess_image(image_bytes: bytes) -> torch.Tensor:
    """Preprocess the uploaded image for model inference"""
    try:
        # Convert bytes to PIL Image
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Standard preprocessing for medical images
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        return transform(image).unsqueeze(0)
    except Exception as e:
        logger.error(f"Image preprocessing error: {str(e)}")
        raise HTTPException(status_code=400, detail="Invalid image format")

# Model loading functions
def load_chest_model():
    """Load pre-trained chest analysis model (CheXNet style)"""
    try:
        # In practice, load your pre-trained model here
        # Example: model = torch.load('chexnet_model.pth')
        # For demo, we'll simulate model loading
        
        import torchvision.models as models
        model = models.densenet121(pretrained=True)
        # Modify final layer for 14 chest pathology classes (CheXNet style)
        model.classifier = torch.nn.Linear(model.classifier.in_features, 14)
        model.eval()
        return model
    except Exception as e:
        logger.error(f"Error loading chest model: {str(e)}")
        return None

def load_fracture_model():
    """Load pre-trained fracture detection model"""
    try:
        # Load fracture-specific model
        import torchvision.models as models
        model = models.resnet50(pretrained=True)
        model.fc = torch.nn.Linear(model.fc.in_features, 2)  # fracture/no fracture
        model.eval()
        return model
    except Exception as e:
        logger.error(f"Error loading fracture model: {str(e)}")
        return None

def load_implant_model():
    """Load pre-trained implant detection model"""
    try:
        # Load implant detection model
        import torchvision.models as models
        model = models.efficientnet_b0(pretrained=True)
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 3)  # no implant/cardiac/orthopedic
        model.eval()
        return model
    except Exception as e:
        logger.error(f"Error loading implant model: {str(e)}")
        return None

# Analysis functions
def analyze_chest_general(image_tensor: torch.Tensor) -> AnalysisResult:
    """Perform general chest analysis"""
    try:
        if chest_model is None:
            raise HTTPException(status_code=500, detail="Chest model not loaded")
        
        with torch.no_grad():
            outputs = chest_model(image_tensor)
            probabilities = torch.sigmoid(outputs)[0]
        
        # CheXNet 14 pathology classes
        pathologies = [
            'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration',
            'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax',
            'Consolidation', 'Edema', 'Emphysema', 'Fibrosis',
            'Pleural_Thickening', 'Hernia'
        ]
        
        findings = {}
        recommendations = []
        max_confidence = 0
        
        for i, pathology in enumerate(pathologies):
            confidence = float(probabilities[i])
            findings[pathology] = {
                'detected': confidence > 0.5,
                'confidence': confidence
            }
            max_confidence = max(max_confidence, confidence)
            
            if confidence > 0.7:
                recommendations.append(f"High probability of {pathology.lower()} detected")
        
        if not recommendations:
            recommendations.append("No significant abnormalities detected in general analysis")
        
        return AnalysisResult(
            timestamp=datetime.now().isoformat(),
            confidence_score=max_confidence,
            findings=findings,
            recommendations=recommendations
        )
    except Exception as e:
        logger.error(f"General chest analysis error: {str(e)}")
        raise HTTPException(status_code=500, detail="General analysis failed")

def analyze_fractures(image_tensor: torch.Tensor) -> AnalysisResult:
    """Analyze for fractures"""
    try:
        if fracture_model is None:
            raise HTTPException(status_code=500, detail="Fracture model not loaded")
        
        with torch.no_grad():
            outputs = fracture_model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]
        
        fracture_probability = float(probabilities[1])
        
        findings = {
            'fracture_detected': fracture_probability > 0.5,
            'confidence': fracture_probability,
            'fracture_locations': []
        }
        
        recommendations = []
        
        if fracture_probability > 0.8:
            recommendations.append("High probability fracture detected - immediate medical attention recommended")
            # Simulate fracture location detection
            findings['fracture_locations'] = ['rib', 'clavicle']
        elif fracture_probability > 0.5:
            recommendations.append("Possible fracture detected - further examination recommended")
        else:
            recommendations.append("No fractures detected")
        
        return AnalysisResult(
            timestamp=datetime.now().isoformat(),
            confidence_score=fracture_probability,
            findings=findings,
            recommendations=recommendations
        )
    except Exception as e:
        logger.error(f"Fracture analysis error: {str(e)}")
        raise HTTPException(status_code=500, detail="Fracture analysis failed")

def analyze_implants(image_tensor: torch.Tensor) -> AnalysisResult:
    """Analyze for implants"""
    try:
        if implant_model is None:
            raise HTTPException(status_code=500, detail="Implant model not loaded")
        
        with torch.no_grad():
            outputs = implant_model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]
        
        implant_types = ['no_implant', 'cardiac_device', 'orthopedic_implant']
        max_prob_idx = torch.argmax(probabilities)
        max_probability = float(probabilities[max_prob_idx])
        detected_implant = implant_types[max_prob_idx]
        
        findings = {
            'implant_detected': detected_implant != 'no_implant',
            'implant_type': detected_implant if detected_implant != 'no_implant' else None,
            'confidence': max_probability,
            'all_probabilities': {
                implant_type: float(prob) 
                for implant_type, prob in zip(implant_types, probabilities)
            }
        }
        
        recommendations = []
        
        if detected_implant == 'cardiac_device' and max_probability > 0.7:
            recommendations.append("Cardiac device detected - verify placement and function")
        elif detected_implant == 'orthopedic_implant' and max_probability > 0.7:
            recommendations.append("Orthopedic implant detected - check for proper positioning")
        else:
            recommendations.append("No significant implants detected")

        return AnalysisResult(
            timestamp=datetime.now().isoformat(),
            confidence_score=max_probability,
            findings=findings,
            recommendations=recommendations
        )
    except Exception as e:
        logger.error(f"Implant analysis error: {str(e)}")
        raise HTTPException(status_code=500, detail="Implant analysis failed")

@app.on_event("startup")
async def startup_event():
    """Load all models on startup"""
    global chest_model, fracture_model, implant_model
    
    logger.info("Loading AI models...")
    chest_model = load_chest_model()
    fracture_model = load_fracture_model()
    implant_model = load_implant_model()
    logger.info("Models loaded successfully")

@app.post("/analyze", response_model=ChestAnalysisResponse)
async def analyze_chest_xray(file: UploadFile = File(...)):
    """
    Comprehensive chest X-ray analysis endpoint
    
    Analyzes uploaded chest X-ray for:
    - General pathologies (14 common conditions)
    - Fractures
    - Implants
    """
    
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read and preprocess image
        image_bytes = await file.read()
        image_tensor = preprocess_image(image_bytes)
        
        logger.info(f"Processing image: {file.filename}")
        
        # Perform all analyses
        general_analysis = analyze_chest_general(image_tensor)
        fracture_analysis = analyze_fractures(image_tensor)
        implant_analysis = analyze_implants(image_tensor)
        
        # Create comprehensive summary
        summary = {
            'overall_risk_level': 'low',
            'critical_findings': [],
            'total_abnormalities': 0,
            'follow_up_required': False
        }
        
        # Determine overall risk and critical findings
        if fracture_analysis.confidence_score > 0.8:
            summary['overall_risk_level'] = 'high'
            summary['critical_findings'].append('Possible fracture')
            summary['follow_up_required'] = True
        
        # Count abnormalities from general analysis
        for pathology, result in general_analysis.findings.items():
            if result['detected']:
                summary['total_abnormalities'] += 1
                if result['confidence'] > 0.8:
                    summary['critical_findings'].append(pathology)
        
        if summary['total_abnormalities'] > 3:
            summary['overall_risk_level'] = 'high' if summary['overall_risk_level'] != 'high' else 'high'
        elif summary['total_abnormalities'] > 0:
            summary['overall_risk_level'] = 'medium'
        
        if implant_analysis.findings['implant_detected']:
            summary['critical_findings'].append(f"Implant detected: {implant_analysis.findings['implant_type']}")
        
        print("general_analysisgeneral_analysisgeneral_analysisgeneral_analysis",general_analysis)
        print("fracture_analysisfracture_analysisfracture_analysisfracture_analysis",fracture_analysis)
        print("implant_analysisimplant_analysisimplant_analysisimplant_analysis",implant_analysis)
        print("summarysummarysummarysummarysummarysummarysummary",summary)

        return ChestAnalysisResponse(
            status="success",
            general_analysis=general_analysis,
            fracture_analysis=fracture_analysis,
            implant_analysis=implant_analysis,
            summary=summary
        )
        
    except Exception as e:
        logger.error(f"Analysis failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": {
            "chest_model": chest_model is not None,
            "fracture_model": fracture_model is not None,
            "implant_model": implant_model is not None
        },
        "timestamp": datetime.now().isoformat()
    }

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Chest X-Ray Analysis API",
        "version": "1.0.0",
        "endpoints": {
            "analyze": "/analyze_chest",
            "health": "/health",
            "docs": "/docs"
        },
        "disclaimer": "This API is for research and educational purposes only. Always consult qualified medical professionals for diagnosis and treatment."
    }

# Medical disclaimer
@app.get("/disclaimer")
async def medical_disclaimer():
    """Medical disclaimer endpoint"""
    return {
        "disclaimer": """
        IMPORTANT MEDICAL DISCLAIMER:
        
        This AI system is intended for research and educational purposes only.
        It is NOT intended for clinical diagnosis or medical decision-making.
        
        - Always consult qualified medical professionals for diagnosis
        - Do not rely solely on AI analysis for medical decisions
        - This system may produce false positives or miss conditions
        - Emergency medical conditions require immediate professional attention
        
        The developers are not responsible for any medical decisions made 
        based on this system's output.
        """
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)