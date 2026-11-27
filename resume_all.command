#!/bin/bash
# LANG-70: (re)start every background job in its own Terminal window. Safe to run again at any time:
#   1. get_data.command        - INCLUDE download (resumes; finished parts are skipped)
#   2. process_data.command    - waits for the download, then landmarks -> training -> index -> evaluation
#   3. translate_model.command - iSign gloss->English T5 model (skipped if it already finished)
cd "$(dirname "$0")" || exit 1
chmod +x get_data.command process_data.command translate_model.command 2>/dev/null
if grep -q "^DONE" data/raw/DOWNLOAD_STATUS 2>/dev/null; then echo "Download already finished."
else open get_data.command; fi
for i in $(seq 1 30); do grep -q "^RUNNING\|^DONE" data/raw/DOWNLOAD_STATUS 2>/dev/null && break; sleep 2; done
if grep -q "^DONE" data/raw/PROCESS_STATUS 2>/dev/null; then echo "Processing already finished."
else open process_data.command; fi
if grep -q "^DONE" data/raw/TRANSLATE_STATUS 2>/dev/null; then echo "Translation model already finished."
else open translate_model.command; fi
echo "Started. Each job has its own window; leave them open. You can close this one."
