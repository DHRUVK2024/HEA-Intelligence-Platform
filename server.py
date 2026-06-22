from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel
import pandas as pd
import numpy as np
import os

from hea_prediction import HEAModelPipeline, parse_formula, calculate_features, feature_names
import corrosion_engine

app = FastAPI(title="HEA Intelligence Platform API")

# Initialize and train pipeline on startup
pipeline = HEAModelPipeline("MPEA_dataset.csv")
pipeline.preprocess()
pipeline.train_and_validate()

class PredictionRequest(BaseModel):
    comp: dict
    temp: float
    grain: float
    proc: str
    formula: str = ""

@app.post("/api/predict")
def predict_alloy(req: PredictionRequest):
    try:
        comp_raw = req.comp
        temp = req.temp
        grain = req.grain
        proc_raw = req.proc

        total = sum(comp_raw.values())
        if total <= 0:
            raise HTTPException(status_code=400, detail="Molar ratios sum must be greater than zero")

        comp_norm = {k: v / total for k, v in comp_raw.items()}

        base_feats = calculate_features(comp_norm, temp)
        input_df = pd.DataFrame([base_feats], columns=feature_names)
        input_df["Grain_Size"] = grain

        method = "CAST" if "CAST" in proc_raw.upper() else ("ANNEAL" if "ANNEAL" in proc_raw.upper() else "OTHER")
        proc_vec = pipeline.enc_proc.transform([[method]])
        proc_cols = pipeline.enc_proc.get_feature_names_out(["Proc"])
        proc_df = pd.DataFrame(proc_vec, columns=proc_cols)
        final_vec = pd.concat([input_df, proc_df], axis=1)

        pred_ys = float(pipeline.model.predict(final_vec)[0])
        vec_val = float(base_feats[0])
        delta_r = float(base_feats[2])
        delta_x = float(base_feats[4])
        s_mix = float(base_feats[6])

        corr_score = float(corrosion_engine.calculate_corrosion_score(comp_norm, vec_val, s_mix, delta_x))
        risk_lbl, _ = corrosion_engine.get_risk_level(corr_score)
        phase_lbl = "BCC — Hard" if vec_val < 6.87 else ("FCC — Soft" if vec_val > 8.0 else "Mixed Phase")
        films = corrosion_engine.get_passive_films(comp_norm)
        expert_txt = corrosion_engine.generate_expert_assessment(pred_ys, phase_lbl, corr_score, comp_norm)

        return {
            "ys": round(pred_ys, 1),
            "corr": round(corr_score, 1),
            "risk": risk_lbl,
            "phase": phase_lbl,
            "vec": round(vec_val, 3),
            "delta_r": round(delta_r, 3),
            "delta_x": round(delta_x, 4),
            "s_mix": round(s_mix, 3),
            "films": films,
            "expert": expert_txt,
            "comp_norm": comp_norm,
            "formula": req.formula if req.formula else "Custom Alloy",
            "temp": temp,
            "grain": grain,
            "proc": proc_raw
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/analytics")
def get_analytics():
    try:
        df = pipeline.X_final.copy()
        df["YS"] = pipeline.y.values
        
        # Sample or limit data points to avoid huge payload size
        df_sampled = df.sample(n=min(200, len(df)), random_state=42)
        
        records = df_sampled[["VEC_mean", "Temperature", "S_mix", "YS"]].to_dict(orient="records")
        return records
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Serve static files
static_dir = os.path.join(os.path.dirname(__file__), "static")
if not os.path.exists(static_dir):
    os.makedirs(static_dir)

@app.get("/")
def read_index():
    return FileResponse(os.path.join(static_dir, "index.html"))

app.mount("/", StaticFiles(directory=static_dir), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="127.0.0.1", port=8501, reload=True)
