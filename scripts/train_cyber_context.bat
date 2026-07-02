@echo off
REM Train Cybersecurity Context Expert
echo ============================================================
echo  Training: Cybersecurity Context Expert
echo ============================================================

set CONFIG=configs\expert_cyber_context.yaml

python scripts\prepare_dataset.py --config %CONFIG%
if ERRORLEVEL 1 (
    echo [ERROR] Dataset preparation failed.
    exit /b 1
)

python -m src.training.train_cyber_context --config %CONFIG% %*
if ERRORLEVEL 1 (
    echo [ERROR] Training failed.
    exit /b 1
)

echo.
echo [DONE] Cybersecurity Context expert training complete.
