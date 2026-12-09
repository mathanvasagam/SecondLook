# lv-bridge: an RTSP / ONVIF camera as a SecondLook camera (CPU only).
#   docker build -f cloud/bridge/Dockerfile -t lv-bridge .
#   docker run --rm --env-file bridge.env lv-bridge --url https://<lv-live>.modal.run --name door
# bridge.env (mode 600) holds LV_LIVE_KEY=... and LV_RTSP_URL=rtsp://admin:secret@cam/stream1: the key and the camera password stay
# out of the command line (and the process list); --wake-url https://<lv-control> adds wake on motion (httpx).
FROM python:3.12-slim
RUN pip install --no-cache-dir "av>=12" "websockets>=13" "opencv-python-headless>=4.9" "numpy>=1.26" "httpx>=0.27"
WORKDIR /app
COPY scripts/_path.py scripts/fake_phone_ws.py scripts/lv_bridge.py /app/
ENTRYPOINT ["python", "/app/lv_bridge.py"]
