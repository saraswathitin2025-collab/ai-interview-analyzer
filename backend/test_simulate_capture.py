import requests

try:
    res = requests.post("http://localhost:8000/api/interview/session/start")
    print("Start status:", res.status_code)
    session_id = res.json()["session_id"]

    # Create dummy video content
    with open("dummy.webm", "wb") as f:
        f.write(b"Fake WebM header and short visual cues mock buffer")

    files = {"video": ("dummy.webm", open("dummy.webm", "rb"), "video/webm")}
    requests.post(f"http://localhost:8000/api/interview/session/{session_id}/capture", files=files)

    # Trigger processStep
    requests.post(f"http://localhost:8000/api/interview/session/{session_id}/process/face-detection")
    requests.post(f"http://localhost:8000/api/interview/session/{session_id}/process/speech")

    # Trigger generateReport
    res_report = requests.post(f"http://localhost:8000/api/interview/session/{session_id}/report")
    print("Report status:", res_report.status_code)
    print("Report response:", res_report.text)

except Exception as e:
    print("Error during simulation workflow:", e)
