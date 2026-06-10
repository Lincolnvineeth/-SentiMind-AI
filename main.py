from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
from fastapi import UploadFile, File
import PyPDF2
from io import BytesIO

app = FastAPI(
    title="SentiMind AI",
    version="1.0"
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained model
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")


class TextInput(BaseModel):
    text: str


@app.get("/")
def home():
    return {
        "project": "SentiMind AI",
        "developer": "Lincoln Vineeth",
        "status": "Online"
    }


@app.post("/predict")
def predict(data: TextInput):

    # Convert text to vector
    text_vector = vectorizer.transform([data.text])

    # Predict sentiment
    prediction = model.predict(text_vector)

    sentiment = prediction[0]

    # Temporary confidence values
    if sentiment == "Positive":
        confidence = 94
    elif sentiment == "Negative":
        confidence = 92
    else:
        confidence = 85

    return {
        "input": data.text,
        "sentiment": sentiment,
        "confidence": confidence,
        "developer": "Lincoln Vineeth"
    }
@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):

    pdf_reader = PyPDF2.PdfReader(BytesIO(await file.read()))

    text = ""

    for page in pdf_reader.pages:
        text += page.extract_text() or ""

    text_vector = vectorizer.transform([text])

    prediction = model.predict(text_vector)

    sentiment = prediction[0]

    if sentiment == "Positive":
        confidence = 94
    elif sentiment == "Negative":
        confidence = 92
    else:
        confidence = 85

    return {
        "sentiment": sentiment,
        "confidence": confidence,
        "characters": len(text),
        "developer": "Lincoln Vineeth"
    }