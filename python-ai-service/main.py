import os
import pandas as pd
from collections import Counter
from fastapi import FastAPI, HTTPException, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel
from supabase import create_client, Client
import json

# --- Environment Setup & Database Connection ---
SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_KEY = os.environ.get("SUPABASE_SERVICE_KEY")
INTERNAL_API_KEY = os.environ.get("INTERNAL_API_KEY")
API_KEY_NAME = "X-API-Key"

try:
    supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
except Exception as e:
    print(f"Error initializing Supabase client: {e}")
    supabase = None

app = FastAPI(title="Breathy AI Reinforcement Learning Service", version="3.0.0")

# --- Security ---
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=True)
async def get_api_key(api_key: str = Security(api_key_header)):
    if INTERNAL_API_KEY and api_key == INTERNAL_API_KEY:
        return api_key
    raise HTTPException(status_code=403, detail="Could not validate credentials")

# --- Pydantic Data Models ---
class Medication(BaseModel):
    name: str; strength: str | None = None; frequency: str | None = None; duration: str | None = None; notes: str | None = None

class AISuggestion(BaseModel):
    medications: list[Medication]; investigations: str | None = None; advice: str | None = None

class AISuggestionResponse(AISuggestion):
    suggestion_type: str

class PatientContext(BaseModel):
    doctorId: str; diagnosis: str

class FeedbackLog(BaseModel):
    doctorId: str
    diagnosis: str
    ai_suggestion: AISuggestion
    doctor_final_prescription: AISuggestion

# --- Core AI Functions ---

def fetch_data(table_name: str, filter_by: dict = None) -> pd.DataFrame:
    """Generic function to fetch data from any table."""
    if not supabase: raise HTTPException(status_code=500, detail="Database connection not initialized.")
    try:
        query = supabase.from_(table_name).select("*")
        if filter_by:
            for key, value in filter_by.items():
                query = query.eq(key, value)
        response = query.execute()
        return pd.DataFrame(response.data) if response.data else pd.DataFrame()
    except Exception as e:
        print(f"Database fetch error from {table_name}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch data from {table_name}.")

def analyze_patterns_with_reinforcement(history_df: pd.DataFrame, feedback_df: pd.DataFrame, diagnosis: str) -> AISuggestion | None:
    """
    This is the core reinforcement learning logic.
    It prioritizes suggestions that have been previously accepted by doctors.
    """
    if history_df.empty and feedback_df.empty: return None

    # Filter for the current diagnosis
    diagnosis_history_df = history_df[history_df['diagnosis'].str.lower() == diagnosis.lower()]
    diagnosis_feedback_df = feedback_df[feedback_df['diagnosis'].str.lower() == diagnosis.lower()]

    # Create a weighted list of prescriptions
    # An accepted suggestion gets a higher weight (e.g., a "vote" of 3)
    # A historical prescription gets a lower weight (a "vote" of 1)
    weighted_prescriptions = []

    # Add historical prescriptions with a base weight
    for med_list in diagnosis_history_df['medications']:
        if isinstance(med_list, list) and med_list:
            med_set = tuple(tuple(sorted(med.items())) for med in med_list)
            weighted_prescriptions.append(med_set)

    # Add feedback data with higher weights for accepted suggestions
    for _, row in diagnosis_feedback_df.iterrows():
        if row['was_accepted']:
            final_prescription = row['doctor_final_prescription']['medications']
            med_set = tuple(tuple(sorted(med.items())) for med in final_prescription)
            # Give accepted suggestions a higher weight
            weighted_prescriptions.extend([med_set] * 3)

    if not weighted_prescriptions: return None

    # Find the most common prescription based on the weighted votes
    most_common_set_tuple = Counter(weighted_prescriptions).most_common(1)[0][0]
    most_common_meds = [dict(med_tuple) for med_tuple in most_common_set_tuple]

    return AISuggestion(medications=most_common_meds, investigations="", advice="")

# --- API Endpoints ---

@app.post("/ai/suggest-prescription", response_model=AISuggestionResponse)
async def suggest_prescription(context: PatientContext, api_key: str = Security(get_api_key)):
    """The main suggestion endpoint, now powered by reinforcement learning."""
    if not context.diagnosis: raise HTTPException(status_code=400, detail="Diagnosis is required.")

    # Fetch both historical data and feedback data
    doctor_history_df = fetch_data("prescriptions", {"doctor_id": context.doctorId})
    doctor_feedback_df = fetch_data("ai_suggestion_feedback", {"doctor_id": context.doctorId})

    # Use the reinforcement learning model
    suggestion = analyze_patterns_with_reinforcement(doctor_history_df, doctor_feedback_df, context.diagnosis)

    if suggestion:
        return AISuggestionResponse(**suggestion.dict(), suggestion_type="personalized_rl")

    # Fallback to platform guidelines if no personal history is found
    platform_history_df = fetch_data("prescriptions") # In a real scenario, filter by specialty
    platform_feedback_df = fetch_data("ai_suggestion_feedback")
    guideline_suggestion = analyze_patterns_with_reinforcement(platform_history_df, platform_feedback_df, context.diagnosis)

    if guideline_suggestion:
        return AISuggestionResponse(**guideline_suggestion.dict(), suggestion_type="guideline_rl")

    return AISuggestionResponse(medications=[], investigations="", advice="", suggestion_type="none")

@app.post("/ai/log-feedback")
async def log_feedback(feedback: FeedbackLog, api_key: str = Security(get_api_key)):
    """
    This new endpoint captures the feedback from the frontend.
    This is the core of the learning loop.
    """
    if not supabase: raise HTTPException(status_code=500, detail="Database connection not initialized.")

    try:
        # Determine if the suggestion was accepted without changes
        was_accepted = feedback.ai_suggestion.dict() == feedback.doctor_final_prescription.dict()

        # Create the feedback record
        feedback_data = {
            "doctor_id": feedback.doctorId,
            "diagnosis": feedback.diagnosis,
            "ai_suggestion": feedback.ai_suggestion.dict(),
            "doctor_final_prescription": feedback.doctor_final_prescription.dict(),
            "was_accepted": was_accepted
        }

        response = supabase.from_("ai_suggestion_feedback").insert(feedback_data).execute()
        
        if response.data:
            return {"status": "success", "message": "Feedback logged successfully."}
        else:
            raise HTTPException(status_code=500, detail="Failed to log feedback.")

    except Exception as e:
        print(f"Error logging feedback: {e}")
        raise HTTPException(status_code=500, detail="An internal error occurred while logging feedback.")

@app.get("/health")
def health_check():
    return {"status": "ok", "database_connected": supabase is not None}
