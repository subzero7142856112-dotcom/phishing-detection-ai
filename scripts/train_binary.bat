@echo off
REM Train Binary Phishing Risk Expert
REM Usage: train_binary.bat [--resume auto]
echo ============================================================
echo  Training: Binary Phishing Risk Expert
echo ============================================================

set CONFIG=configs\expert_binary.yaml

python scripts\prepare_dataset.py --config %CONFIG%
if ERRORLEVEL 1 (
    echo [ERROR] Dataset preparation failed.
    exit /b 1
)

python -m src.training.train_binary --config %CONFIG% %*
if ERRORLEVEL 1 (
    echo [ERROR] Training failed.
    exit /b 1
)

echo.
echo [DONE] Binary expert training complete.
