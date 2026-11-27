#!/bin/sh
# Runs as root in the agent's container after the agent has stopped.
mkdir -p /logs/verifier
rm -f /logs/verifier/reward.txt
exec python3 /tests/grade.py
