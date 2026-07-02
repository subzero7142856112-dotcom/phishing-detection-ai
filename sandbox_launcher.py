"""
sandbox_launcher.py - Windows Sandbox Launcher for suspicious email analysis
"""
import os, sys, subprocess, ctypes, tempfile, re
from pathlib import Path

SANDBOX_EXE  = r"C:\Windows\System32\WindowsSandbox.exe"
FEATURE_NAME = "Containers-DisposableClientVM"

def is_admin():
    try: return ctypes.windll.shell32.IsUserAnAdmin()
    except: return False

def is_sandbox_enabled():
    return Path(SANDBOX_EXE).exists()

def enable_sandbox():
    print("Enabling Windows Sandbox...")
    if not is_admin():
        cmd = 'Enable-WindowsOptionalFeature -FeatureName "Containers-DisposableClientVM" -Online -NoRestart'
        subprocess.Popen(
            ["powershell", "-Command", 'Start-Process powershell -Verb RunAs -ArgumentList \'-Command "' + cmd + '"\''],
            creationflags=subprocess.CREATE_NO_WINDOW
        )
        return True
    result = subprocess.run(
        ["powershell", "-Command", 'Enable-WindowsOptionalFeature -FeatureName "Containers-DisposableClientVM" -Online -NoRestart'],
        capture_output=True, text=True
    )
    return result.returncode == 0

def extract_urls(text):
    found = re.findall(r"https?://[^\s<>\"'\)\]]+|www\.[a-zA-Z0-9\-]+\.[a-zA-Z]{2,}[^\s<>\"'\)\]]*", text)
    return list(set(u.rstrip(".,;:!?)") for u in found))

def launch_sandbox(email_text, urls=None):
    if urls is None:
        urls = extract_urls(email_text)

    print("Preparing sandbox... URLs: " + str(len(urls)))

    if not is_sandbox_enabled():
        if not enable_sandbox():
            return False

    temp_dir = Path(tempfile.mkdtemp(prefix="phishing_sandbox_"))

    # Email file
    email_content  = "WARNING: SUSPICIOUS EMAIL - Safe Analysis\n"
    email_content += "=" * 50 + "\n\n" + email_text
    if urls:
        email_content += "\n\n" + "=" * 50 + "\nURLs (" + str(len(urls)) + "):\n"
        for u in urls: email_content += "  - " + u + "\n"
    (temp_dir / "suspicious_email.txt").write_text(email_content, encoding="utf-8")

    # Startup script
    script = "Set-ExecutionPolicy Bypass -Scope Process -Force\n"
    script += "Start-Process notepad.exe -ArgumentList 'C:\\Users\\WDAGUtilityAccount\\Desktop\\suspicious_email.txt'\n"
    script += "Start-Sleep -Seconds 2\n"
    for url in urls[:5]:
        safe = url.replace('"','').replace("'",'').replace("\\","/")
        script += "Start-Process 'msedge.exe' -ArgumentList '--inprivate " + safe + "'\n"
        script += "Start-Sleep -Seconds 1\n"
    script += "Add-Type -AssemblyName PresentationFramework\n"
    script += "[System.Windows.MessageBox]::Show('Safe Sandbox Mode`n`nIsolated from your real computer.`nClose when done - everything is deleted.','Phishing Analysis','OK','Warning')\n"
    (temp_dir / "sandbox_startup.ps1").write_text(script, encoding="utf-8")

    # WSB config
    wsb  = "<Configuration>\n"
    wsb += "  <MappedFolders>\n    <MappedFolder>\n"
    wsb += "      <HostFolder>" + str(temp_dir) + "</HostFolder>\n"
    wsb += "      <SandboxFolder>C:\\Users\\WDAGUtilityAccount\\Desktop</SandboxFolder>\n"
    wsb += "      <ReadOnly>true</ReadOnly>\n    </MappedFolder>\n  </MappedFolders>\n"
    wsb += "  <LogonCommand>\n"
    wsb += "    <Command>cmd.exe /c start /wait powershell.exe -ExecutionPolicy Bypass -WindowStyle Hidden -File \"C:\\Users\\WDAGUtilityAccount\\Desktop\\sandbox_startup.ps1\"</Command>\n"
    wsb += "  </LogonCommand>\n"
    wsb += "  <MemoryInMB>2048</MemoryInMB>\n"
    wsb += "  <AudioInput>Disable</AudioInput>\n  <VideoInput>Disable</VideoInput>\n"
    wsb += "  <PrinterRedirection>Disable</PrinterRedirection>\n"
    wsb += "  <ClipboardRedirection>Disable</ClipboardRedirection>\n"
    wsb += "</Configuration>"
    wsb_path = temp_dir / "phishing_analysis.wsb"
    wsb_path.write_text(wsb, encoding="utf-8")

    print("Launching: " + str(wsb_path))
    subprocess.Popen([SANDBOX_EXE, str(wsb_path)])
    print("Sandbox launched!")
    return True

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--email", required=True)
    p.add_argument("--urls", default="")
    args = p.parse_args()
    launch_sandbox(args.email, args.urls.split() if args.urls else None)
