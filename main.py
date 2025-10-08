import os
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from dotenv import load_dotenv
from groq import Groq
import requests

# --- Load environment variables ---
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
SERPAPI_KEY = os.getenv("SERPAPI_KEY")

app = FastAPI(title="AI Supply Chain Anomaly Detector")

# ---------- Data Models ----------
class DataPoint(BaseModel):
    date: str
    quantity: float

class DemandData(BaseModel):
    material: str
    data: List[DataPoint]

# ---------- Anomaly Detection ----------
def detect_anomalies(df: pd.DataFrame):
    """
    Hybrid anomaly detection using IQR (for small datasets) and Z-score (for larger datasets).
    Returns anomalies with confidence scores.
    """
    anomalies = pd.DataFrame()

    if len(df) < 10:
        # --- IQR Method ---
        q1 = df['quantity'].quantile(0.25)
        q3 = df['quantity'].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        anomalies = df[(df['quantity'] < lower) | (df['quantity'] > upper)]
        if not anomalies.empty:
            anomalies["confidence"] = np.abs((anomalies["quantity"] - q3) / iqr).round(2)
    else:
        # --- Z-Score Method ---
        df['z_score'] = (df['quantity'] - df['quantity'].mean()) / df['quantity'].std()
        anomalies = df[np.abs(df['z_score']) > 2.0]  # slightly lower threshold for sensitivity
        if not anomalies.empty:
            anomalies["confidence"] = np.abs(anomalies["z_score"]).round(2)

    return anomalies


# ---------- External Context (Optional) ----------
def get_external_context(material: str):
    """
    Optional: Get material price trend context via SerpAPI (helps AI reasoning).
    """
    if not SERPAPI_KEY:
        return ""
    try:
        url = f"https://serpapi.com/search.json?engine=google&q={material}+price+trend+2025&api_key={SERPAPI_KEY}"
        res = requests.get(url).json()
        snippet = res.get("organic_results", [{}])[0].get("snippet", "")
        return snippet
    except Exception:
        return ""


# ---------- AI Explanation via Groq ----------
def generate_ai_explanation(material: str, anomalies: List[dict], context: str):
    """
    Generates AI insight using Groq Llama-3.1 model.
    """
    if not anomalies:
        return f"No unusual demand patterns detected for {material}. Trends look stable."

    anomaly_text = "\n".join([
        f"- {a['date']}: {a['quantity']} units (Confidence: {a.get('confidence', 1.0)})"
        for a in anomalies
    ])

    prompt = f"""
    Material: {material}
    Detected Anomalies:
    {anomaly_text}

    External Context: {context}

    As a supply chain analyst, explain what might be causing these anomalies
    and recommend what actions procurement teams should take.
    """

    try:
        client = Groq(api_key=GROQ_API_KEY)

        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You are a data-driven supply chain expert."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.5
        )

        return completion.choices[0].message.content.strip()

    except Exception as e:
        return f"AI insight unavailable: {str(e)}"


# ---------- Main API Endpoint ----------
@app.post("/detect-anomalies")
def detect_supply_chain_anomalies(request: DemandData):
    """
    Detect anomalies in material demand data and generate AI insights.
    """
    try:
        # --- Prepare Data ---
        df = pd.DataFrame([{"date": d.date, "quantity": d.quantity} for d in request.data])
        df['date'] = pd.to_datetime(df['date'])
        df.sort_values('date', inplace=True)

        # --- Detect Anomalies ---
        anomalies = detect_anomalies(df)
        anomaly_list = anomalies.to_dict(orient="records")

        # --- External Context + AI Insight ---
        context = get_external_context(request.material)
        ai_insight = generate_ai_explanation(request.material, anomaly_list, context)

        # --- Build Response ---
        return {
            "material": request.material,
            "anomalies": [
                {
                    "date": str(a["date"].date()),
                    "quantity": a["quantity"],
                    "confidence": a.get("confidence", 1.0)
                }
                for a in anomaly_list
            ],
            "ai_insight": ai_insight
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
