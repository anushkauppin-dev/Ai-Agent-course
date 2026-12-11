#!/bin/bash

# No -w (watch mode): that is for local development only.
chainlit run agentic_chatbot.py --port 10000 --host 0.0.0.0
