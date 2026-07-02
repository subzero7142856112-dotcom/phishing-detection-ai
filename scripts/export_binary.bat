@echo off
REM Export Binary Phishing Risk Expert
echo ============================================================
echo  Exporting: Binary Phishing Risk Expert
echo ============================================================

python -m src.packaging.export_expert ^
    --expert binary ^
    --model_dir artifacts\expert_models\binary_phishing_risk ^
    --output artifacts\exported_packages\binary_phishing_risk.zip
    --overwrite

if ERRORLEVEL 1 (
    echo [ERROR] Export failed.
    exit /b 1
)

python -m src.packaging.verify_expert_package ^
    --package artifacts\exported_packages\binary_phishing_risk.zip

echo [DONE] Binary expert exported and verified.
