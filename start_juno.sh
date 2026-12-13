#!/bin/bash
# Start JUNO on Linux/macOS
cd "$(dirname "$0")"

PY=python3
[ -x venv/bin/python ] && PY=venv/bin/python

echo "========================================="
echo "   JUNO AI Voice Assistant"
echo "========================================="

if [ ! -f registered_faces.json ] && [ "${JUNO_REQUIRE_AUTH:-1}" != "0" ]; then
    echo "No face registered yet - starting registration first."
    "$PY" register_face.py || exit 1
fi

echo "Starting JUNO server - open http://localhost:8000 and blink to log in."
exec "$PY" server.py
