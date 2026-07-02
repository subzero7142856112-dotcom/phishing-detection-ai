@echo off
REM Train Intent & Legitimate Context Expert
echo ============================================================
echo  Training: Intent and Legitimate Context Expert
echo ============================================================

set CONFIG=configs\expert_intent_context.yaml

python scripts\prepare_dataset.py --config %CONFIG%
if ERRORLEVEL 1 (
    echo [ERROR] Dataset preparation failed.
    exit /b 1
)

python -m src.training.train_intent_context --config %CONFIG% %*
if ERRORLEVEL 1 (
    echo [ERROR] Training failed.
    exit /b 1
)

echo.
echo [DONE] Intent Context expert training complete.
