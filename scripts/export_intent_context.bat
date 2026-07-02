@echo off
REM Export Intent and Legitimate Context Expert
echo ============================================================
echo  Exporting: Intent and Legitimate Context Expert
echo ============================================================

python -m src.packaging.export_expert ^
    --expert intent_context ^
    --model_dir artifacts\expert_models\intent_context ^
    --output artifacts\exported_packages\intent_context.zip

if ERRORLEVEL 1 (
    echo [ERROR] Export failed.
    exit /b 1
)

python -m src.packaging.verify_expert_package ^
    --package artifacts\exported_packages\intent_context.zip

echo [DONE] Intent Context expert exported and verified.
