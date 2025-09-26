# filename: app.py

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import whisper
import shutil
import os
from uuid import uuid4

app = FastAPI(title="Offline Whisper Transcription API")

# Load the Whisper model once at startup
# You can choose: tiny, base, small, medium, large
model = whisper.load_model("medium")

@app.get("/")
async def root():
    return {"message": "Howdy mate, this api is running!!"}

@app.post("/transcribe_translate")
async def transcribe_translate(file: UploadFile = File(...)):
    # Check file type
    if not file.filename.endswith((".mp3", ".wav", ".m4a")):
        raise HTTPException(status_code=400, detail="Invalid file type. Only mp3, wav, m4a allowed.")

    # Generate a unique temporary file name
    temp_filename = f"temp_{uuid4().hex}_{file.filename}"
    
    try:
        # Save the uploaded file
        with open(temp_filename, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Transcribe and translate to English
        result = model.transcribe(temp_filename, task="translate")
        transcription = result.get("text", "")
        
        # Optionally, return detected language as well
        detected_language = result.get("language", "unknown")
        
        return JSONResponse(content={
            "original_language": detected_language,
            "english_text": transcription
        })
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during transcription: {str(e)}")
    
    finally:
        # Clean up temporary file
        if os.path.exists(temp_filename):
            os.remove(temp_filename)
