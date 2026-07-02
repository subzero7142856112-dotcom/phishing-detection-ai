# -*- coding: utf-8 -*-
"""
api.py — FastAPI Backend for Phishing Detection Web App

Setup:
    pip install fastapi uvicorn python-dotenv

Run:
    python api.py
    (يشتغل على http://localhost:8000)

Endpoints:
    POST /analyze  — تحليل إيميل واحد
    GET  /health   — فحص حالة النظام
    GET  /         — يفتح الـ Web App مباشرة
"""

from __future__ import annotations

import os
import sys
import logging
from pathlib import Path
from typing import Optional

# Add project root to path
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ============================================================
# Gmail Deep Scan — Optional Feature
# ============================================================
_GMAIL_ENABLED = False
_gmail_error = None
try:
    from src.integrations.gmail_routes import gmail_router
    _GMAIL_ENABLED = True
    print("Gmail Deep Scan module loaded ✅")
except Exception as _e:
    _gmail_error = str(_e)
    print(f"Gmail Deep Scan not available: {_e}")

_OUTLOOK_ENABLED = False
_outlook_error = None
try:
    from src.integrations.outlook_routes import outlook_router
    _OUTLOOK_ENABLED = True
    print("Outlook Deep Scan module loaded ✅")
except Exception as _e:
    _outlook_error = str(_e)
    print(f"Outlook Deep Scan not available: {_e}")


from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ============================================================
# Config
# ============================================================
EXPERTS_DIR = os.getenv("EXPERTS_DIR", "artifacts/expert_models_collected")
FUSION_DIR  = os.getenv("FUSION_DIR",  "artifacts/fusion_v2")
DEVICE      = os.getenv("DEVICE",      None)
HOST        = os.getenv("HOST",        "0.0.0.0")
PORT        = int(os.getenv("PORT",    "8000"))
WEB_APP     = os.getenv("WEB_APP",     "phishing_detector_dark.html")

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# ============================================================
# Load system at startup
# ============================================================
print("Loading phishing detection system...")

from src.common.logging_utils import configure_root_logger
from src.common.device import get_device
from src.inference.single_email_predict import predict_single

configure_root_logger()
_device = get_device() if not DEVICE else DEVICE

# Preload experts once at startup
from src.inference.ensemble_runner import EnsembleRunner
_base = Path(EXPERTS_DIR)
_runner = EnsembleRunner.from_dirs(
    binary_dir=str(_base / "binary_phishing_risk"),
    cyber_context_dir=str(_base / "cyber_context"),
    intent_context_dir=str(_base / "intent_context"),
    device=_device,
)

_fusion = None
if Path(FUSION_DIR).exists():
    try:
        from src.fusion.fusion_predictor import FusionPredictor
        _fusion = FusionPredictor.load(FUSION_DIR)
        print(f"Fusion loaded from {FUSION_DIR}")
    except Exception as e:
        print(f"Fusion load failed: {e}")

print(f"System ready on {_device}!")

# ============================================================
# FastAPI App
# ============================================================
app = FastAPI(
    title="Phishing Detection API",
    description="AI-Powered Email Threat Analysis",
    version="1.0.0",
)

# Allow browser requests from HTML file
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register Gmail Deep Scan routes
if _GMAIL_ENABLED:
    app.include_router(gmail_router)
    print("✅ Gmail Deep Scan routes registered")

# Register Outlook Deep Scan routes
if _OUTLOOK_ENABLED:
    app.include_router(outlook_router)
    print("✅ Outlook Deep Scan routes registered")

# ============================================================
# Request / Response Models
# ============================================================
class EmailRequest(BaseModel):
    body:        str
    subject:     Optional[str] = ""
    from_addr:   Optional[str] = ""
    reply_to:    Optional[str] = ""
    return_path: Optional[str] = ""
    spf_result:  Optional[str] = ""
    dkim_result: Optional[str] = ""
    dmarc_result:Optional[str] = ""
    urls:        Optional[str] = ""

class AnalysisResponse(BaseModel):
    verdict:     str
    risk_score:  float
    confidence:  float
    risk_pct:    int
    binary_score:float
    cyber_score: float
    intent_label:str
    fusion_score:float
    evidence:    list
    recommendation: str

# ============================================================
# Endpoints
# ============================================================

@app.get("/")
async def serve_webapp():
    """يفتح الـ Web App مباشرة في المتصفح"""
    html_path = Path(WEB_APP)
    if html_path.exists():
        return FileResponse(html_path, media_type="text/html")
    return JSONResponse({"message": "Web app not found. Place phishing_detector_dark.html in project root."})


@app.get("/health")
async def health():
    """فحص حالة النظام"""
    return {
        "status": "ok",
        "device": _device,
        "experts_loaded": _runner.loaded_experts(),
        "fusion_loaded": _fusion is not None,
        "fusion_dir": FUSION_DIR,
    }


@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_email(req: EmailRequest):
    """
    تحليل إيميل كامل.
    
    يرجع verdict + risk_score + evidence + تفاصيل كل expert.
    """
    try:
        # Build optional fields from analyzers
        from src.analyzers.analyzer_pipeline import run_analyzers
        _gsb_key = os.getenv("GOOGLE_SAFE_BROWSING_KEY", "")
        analyzer_scores = run_analyzers(
            body=req.body or "",
            subject=req.subject or "",
            from_addr=req.from_addr or "",
            reply_to=req.reply_to or "",
            return_path=req.return_path or "",
            spf_result=req.spf_result or "",
            dkim_result=req.dkim_result or "",
            dmarc_result=req.dmarc_result or "",
            urls=req.urls or "",
            use_blacklist_apis=bool(_gsb_key),
            gsb_key=_gsb_key or None,
        )

        optional_fields = {
            "url_score":     max(
                analyzer_scores.get("url_score", 0.0),
                analyzer_scores.get("typosquat_score", 0.0)
            ),
            "sender_score":  max(
                analyzer_scores.get("sender_score", 0.0),
                analyzer_scores.get("header_score", 0.0)
            ),
            "blacklist_hit": analyzer_scores.get("blacklist_hit", 0.0),
            "rule_score":    0.0,
        }

        # Run 3 experts
        eo = _runner.predict(
            f"Subject: {req.subject or ''}\nFrom: {req.from_addr or ''}\n{req.body}",
            optional_fields=optional_fields,
        )

        # Fusion
        from src.inference.single_email_predict import _rule_based_fusion, _format_expert_outputs
        from src.inference.explain import generate_evidence

        result = _fusion.predict(eo) if _fusion else _rule_based_fusion(eo)
        fmt    = _format_expert_outputs(eo)
        evidence = generate_evidence(eo, result["final_verdict"], result["final_risk_score"])

        # --- Trusted Domain Override ---
        # Only applies to sender domain — NOT to URLs in the email body
        # Free email providers (gmail, yahoo...) never get trusted override
        try:
            import json as _json, re as _re
            from pathlib import Path as _Path
            _FREE_PROVIDERS = {
                "gmail.com","yahoo.com","hotmail.com","outlook.com",
                "protonmail.com","icloud.com","aol.com","mail.com",
                "proton.me","yandex.com","zoho.com","fastmail.com",
            }
            _trusted_path = _Path("data/trusted_domains.json")
            if _trusted_path.exists() and req.from_addr:
                _trusted = set(_json.load(open(_trusted_path, encoding="utf-8")))
                _email_match = _re.search(r'@([\w.\-]+\.\w{2,})', req.from_addr)
                if _email_match:
                    _sender_domain = _email_match.group(1).lower()
                    _root = ".".join(_sender_domain.split(".")[-2:])
                    _has_subdomain = _sender_domain.count(".") >= 2
                    _is_trusted = _sender_domain in _trusted or _root in _trusted
                    _is_free = _sender_domain in _FREE_PROVIDERS or _root in _FREE_PROVIDERS

                    if _is_trusted and not _is_free:
                        _score = result["final_risk_score"]
                        if _has_subdomain:
                            if _score > 0.60:
                                result["final_risk_score"] = round(_score * 0.50, 4)
                                result["final_verdict"] = "suspicious" if result["final_risk_score"] > 0.20 else "legitimate"
                                result["confidence"] = 0.65
                        else:
                            if _score > 0.40:
                                result["final_risk_score"] = round(_score * 0.25, 4)
                                result["final_verdict"] = "suspicious" if result["final_risk_score"] > 0.20 else "legitimate"
                                result["confidence"] = 0.70
        except Exception:
            pass

        verdict    = result["final_verdict"]
        risk_score = result["final_risk_score"]
        risk_pct   = int(risk_score * 100)

        # Recommendation
        rec_map = {
            "phishing":   "Do not click any links or provide personal information. Delete and report this email immediately.",
            "suspicious": "Verify the sender identity before responding. Do not click unknown links.",
            "legitimate": "This email appears safe. Always stay vigilant with unexpected requests.",
        }

        return AnalysisResponse(
            verdict=verdict,
            risk_score=round(risk_score, 4),
            confidence=round(result.get("confidence", 0.0), 4),
            risk_pct=risk_pct,
            binary_score=round(fmt["binary"]["phishing_score"], 4),
            cyber_score=round(fmt["cyber_context"]["cyber_context_score"], 4),
            intent_label=fmt["intent_context"]["intent_context_label"],
            fusion_score=round(risk_score, 4),
            evidence=evidence[:5],
            recommendation=rec_map.get(verdict, ""),
        )

    except Exception as exc:
        logger.error("Analysis error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


# ============================================================
# URL Checker Endpoints (Multi-layer)
# ============================================================

# Load URL checker
_URL_CHECKER_ENABLED = False
try:
    from src.integrations.url_checker import auto_check_url, check_virustotal, get_urlscan_result, get_virustotal_analysis
    _URL_CHECKER_ENABLED = True
    print("URL Checker module loaded ✅")
except Exception as _uce:
    print(f"URL Checker not available: {_uce}")


class UrlCheckRequest(BaseModel):
    url: str

class UrlScanPollRequest(BaseModel):
    scan_id: str

class VtAnalysisPollRequest(BaseModel):
    analysis_id: str


@app.post("/check_url/auto")
async def check_url_auto(req: UrlCheckRequest):
    """
    Auto URL check: Google Safe Browsing + URLScan.io submit.
    Called when model verdict is Suspicious or Dangerous.
    """
    if not _URL_CHECKER_ENABLED:
        raise HTTPException(status_code=503, detail="URL Checker not configured")
    try:
        result = auto_check_url(req.url)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/check_url/virustotal")
async def check_url_virustotal(req: UrlCheckRequest):
    """
    Manual VirusTotal check — triggered by user button click.
    Rate limit: 4 req/min on free plan.
    """
    if not _URL_CHECKER_ENABLED:
        raise HTTPException(status_code=503, detail="URL Checker not configured")
    try:
        result = check_virustotal(req.url)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/check_url/urlscan/{scan_id}")
async def poll_urlscan(scan_id: str):
    """Poll URLScan.io result by scan_id."""
    if not _URL_CHECKER_ENABLED:
        raise HTTPException(status_code=503, detail="URL Checker not configured")
    try:
        result = get_urlscan_result(scan_id)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/check_url/virustotal/analysis/{analysis_id}")
async def poll_virustotal(analysis_id: str):
    """Poll VirusTotal analysis result by analysis_id."""
    if not _URL_CHECKER_ENABLED:
        raise HTTPException(status_code=503, detail="URL Checker not configured")
    try:
        result = get_virustotal_analysis(analysis_id)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================
# Sandbox Endpoint
# ============================================================

class SandboxRequest(BaseModel):
    email_text: str
    urls: Optional[list] = []

@app.post("/open_sandbox")
async def open_sandbox(req: SandboxRequest):
    """فتح Windows Sandbox لفحص الإيميل المشبوه."""
    import platform
    if platform.system() != "Windows":
        return JSONResponse({"status": "error", "message": "Windows Sandbox is only available on Windows."})
    try:
        from sandbox_launcher import launch_sandbox
        urls = req.urls or []
        success = launch_sandbox(req.email_text, urls)
        if success:
            return JSONResponse({"status": "launched", "message": "Sandbox opened successfully. Analyze safely!"})
        else:
            return JSONResponse({"status": "error", "message": "Could not launch Sandbox. Please enable it from Windows Features."})
    except ImportError:
        return JSONResponse({"status": "error", "message": "sandbox_launcher.py not found in project root."})
    except SystemExit:
        return JSONResponse({"status": "launched", "message": "Administrator privileges requested. Sandbox will open after confirmation."})
    except Exception as exc:
        return JSONResponse({"status": "error", "message": str(exc)})

# ============================================================
# Run
# ============================================================
if __name__ == "__main__":
    import uvicorn
    import webbrowser
    import threading
    print(f"Starting API on http://{HOST}:{PORT}")
    print(f"Web App: http://localhost:{PORT}/")
    print(f"API Docs: http://localhost:{PORT}/docs")
    # فتح المتصفح تلقائياً بعد ثانيتين
    threading.Timer(2.0, lambda: webbrowser.open(f"http://localhost:{PORT}")).start()
    uvicorn.run("api:app", host=HOST, port=PORT, reload=False)
