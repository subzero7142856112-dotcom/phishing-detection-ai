@echo off
REM Export Cybersecurity Context Expert
echo ============================================================
echo  Exporting: Cybersecurity Context Expert
echo ============================================================

python -m src.packaging.export_expert ^
    --expert cyber_context ^
    --model_dir artifacts\expert_models\cyber_context ^
    --output artifacts\exported_packages\cyber_context.zip

if ERRORLEVEL 1 (
    echo [ERROR] Export failed.
    exit /b 1
)

python -m src.packaging.verify_expert_package ^
    --package artifacts\exported_packages\cyber_context.zip

echo [DONE] Cybersecurity Context expert exported and verified.
