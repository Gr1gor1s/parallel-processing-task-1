#!/bin/bash
# build.sh -- turn report.md into report.pdf (pandoc + xelatex on Fedora).
#   ./report/build.sh      (works from Fedora or from the container)
cmd='cd ~/pds-hw1/report && pandoc report.md --pdf-engine=xelatex -V mainfont="DejaVu Serif" -V monofont="Adwaita Mono" -V monofontoptions="Scale=0.95" -o report.pdf'
if command -v pandoc >/dev/null; then sh -c "$cmd"; else distrobox-host-exec sh -c "$cmd"; fi
