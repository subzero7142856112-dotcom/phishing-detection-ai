# -*- coding: utf-8 -*-
"""
sandbox_launcher.py

يشغّل Windows Sandbox تلقائياً لفحص الإيميلات المشبوهة.
- يتحقق إذا Sandbox مفعّل
- إذا لا → يفعّله تلقائياً (يطلب Admin مرة واحدة)
- يفتح الإيميل والروابط داخل الـ Sandbox بأمان كامل

Usage:
    python sandbox_launcher.py --email "email text here" --urls "url1 url2"
"""

import os
import sys
import subprocess
import ctypes
import tempfile
import re
import argparse
import time
from pathlib import Path

SANDBOX_EXE = r"C:\Windows\System32\WindowsSandbox.exe"
FEATURE_NAME = "Containers-DisposableClientVM"


def is_admin():
    """هل الـ script يشتغل كـ Admin؟"""
    try:
        return ctypes.windll.shell32.IsUserAnAdmin()
    except:
        return False


def is_sandbox_enabled():
    """هل Windows Sandbox مفعّل؟"""
    return Path(SANDBOX_EXE).exists()


def enable_sandbox():
    """
    فعّل Windows Sandbox تلقائياً.
    يطلب Admin permissions مرة واحدة.
    """
    print("Windows Sandbox is not enabled. Enabling now...")

    if not is_admin():
        print("Requesting administrator privileges...")
        # شغّل PowerShell كـ Admin بشكل منفصل بدون إيقاف الـ API
        ps_cmd = f'Enable-WindowsOptionalFeature -FeatureName "{FEATURE_NAME}" -Online -NoRestart'
        subprocess.Popen(
            ["powershell", "-Command",
             f'Start-Process powershell -Verb RunAs -ArgumentList \'-Command "{ps_cmd}"\''],
            creationflags=subprocess.CREATE_NO_WINDOW
        )
        return True  # نفترض إنه راح يشتغل بعد restart

    # تفعيل الـ Sandbox
    result = subprocess.run(
        [
            "powershell", "-Command",
            f'Enable-WindowsOptionalFeature -FeatureName "{FEATURE_NAME}" -Online -NoRestart'
        ],
        capture_output=True, text=True
    )

    if result.returncode == 0:
        print("Windows Sandbox enabled successfully!")
        print("NOTE: A restart may be required for full functionality.")
        return True
    else:
        print(f"Failed to enable Sandbox: {result.stderr}")
        return False


def extract_urls(text):
    """استخرج URLs من النص."""
    pattern = r"https?://[^\s<>\"'\[\]{}|\\^`]+"
    return re.findall(pattern, text)


def create_sandbox_config(email_text, urls):
    """
    أنشئ ملف .wsb (Windows Sandbox Configuration)
    مع الإيميل والروابط جاهزة للفتح.
    """
    # اكتب الإيميل في ملف مؤقت
    temp_dir = Path(tempfile.mkdtemp())
    email_file = temp_dir / "suspicious_email.txt"
    email_file.write_text(
        f"⚠️ SUSPICIOUS EMAIL — Open and analyze safely\n"
        f"{'='*60}\n\n"
        f"{email_text}\n\n"
        f"{'='*60}\n"
        f"URLs found ({len(urls)}):\n" +
        "\n".join(f"  • {u}" for u in urls),
        encoding="utf-8"
    )

    # بناء أوامر فتح الروابط
    url_commands = ""
    for url in urls[:5]:  # أول 5 URLs فقط
        url_commands += f'Start-Process "{url}"\n'

    # startup script داخل الـ Sandbox
    startup_script = temp_dir / "sandbox_startup.ps1"
    url_lines = ""
    for url in urls[:5]:
        url_lines += f'Start-Process "msedge.exe" -ArgumentList "--inprivate", "{url}"
        Start-Sleep -Seconds 1
        '

    startup_script.write_text(
        f"""Set-ExecutionPolicy Bypass -Scope Process -Force

# Open email file
Start-Process notepad.exe -ArgumentList "C:\Users\WDAGUtilityAccount\Desktop\suspicious_email.txt"
Start-Sleep -Seconds 2

# Open URLs in Edge InPrivate inside Sandbox
{url_lines}
# Done message
Add-Type -AssemblyName PresentationFramework
[System.Windows.MessageBox]::Show("Safe Sandbox Mode`n`nThis environment is completely isolated.`nClose this window when done - everything will be deleted.", "Phishing Analysis - Safe Mode", "OK", "Warning")
""",
        encoding="utf-8"
    )

    # WSB config file
    wsb_config = temp_dir / "phishing_analysis.wsb"
    wsb_config.write_text(
        f"""<Configuration>
  <MappedFolders>
    <MappedFolder>
      <HostFolder>{str(temp_dir)}</HostFolder>
      <SandboxFolder>C:\\Users\\WDAGUtilityAccount\\Desktop</SandboxFolder>
      <ReadOnly>true</ReadOnly>
    </MappedFolder>
  </MappedFolders>
  <LogonCommand>
    <Command>powershell.exe -ExecutionPolicy Bypass -File C:\\Users\\WDAGUtilityAccount\\Desktop\\sandbox_startup.ps1</Command>
  </LogonCommand>
  <MemoryInMB>2048</MemoryInMB>
  <AudioInput>Disable</AudioInput>
  <VideoInput>Disable</VideoInput>
  <PrinterRedirection>Disable</PrinterRedirection>
  <ClipboardRedirection>Disable</ClipboardRedirection>
</Configuration>""",
        encoding="utf-8"
    )

    return str(wsb_config)


def launch_sandbox(email_text, urls=None):
    """
    الدالة الرئيسية — تحقق وشغّل الـ Sandbox.
    """
    if urls is None:
        urls = extract_urls(email_text)

    print(f"Preparing sandbox for suspicious email analysis...")
    print(f"URLs detected: {len(urls)}")

    # تحقق من الـ Sandbox
    if not is_sandbox_enabled():
        success = enable_sandbox()
        if not success:
            print("Could not enable Windows Sandbox.")
            print("Please enable it manually: Settings → Apps → Optional Features → Windows Sandbox")
            return False
        time.sleep(2)

    # أنشئ الـ config
    wsb_file = create_sandbox_config(email_text, urls)
    print(f"Sandbox config created: {wsb_file}")

    # شغّل الـ Sandbox
    print("Launching Windows Sandbox...")
    subprocess.Popen([SANDBOX_EXE, wsb_file])
    print("Sandbox launched! The email and URLs are open inside safely.")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch Windows Sandbox for suspicious email analysis")
    parser.add_argument("--email", required=True, help="Email text to analyze")
    parser.add_argument("--urls", default="", help="Space-separated URLs to open")
    args = parser.parse_args()

    urls = args.urls.split() if args.urls else extract_urls(args.email)
    launch_sandbox(args.email, urls)
