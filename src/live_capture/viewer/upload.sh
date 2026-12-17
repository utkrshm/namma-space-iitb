#!/bin/bash
# upload deploy/auditorium/<files> to R2 gausswalk-scenes under auditorium/ (args: file paths relative to deploy/auditorium)
cd /home/utkarsh/web-viewer
ct() { case "$1" in *.json) echo application/json;; *.mp4) echo video/mp4;; *.png) echo image/png;; *.jpg) echo image/jpeg;; *) echo application/octet-stream;; esac; }
for f in "$@"; do
  npx wrangler r2 object put "gausswalk-scenes/auditorium/$f" --file "/home/utkarsh/final_capture/deploy/auditorium/$f" --content-type "$(ct $f)" --remote > /dev/null 2>&1 && echo "ok $f" || echo "FAILED $f"
done
