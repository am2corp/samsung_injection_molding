#!/bin/bash

RELEASE_DIR="./samsung_release"
UI_DIR="./ui"

OUTPUT_ZIP="$1"   # The name of the resulting file

# Define exclusions (space-separated)
# Use -x to exclude files/folders
# Note: Use quotes and wildcards carefully
EXCLUSIONS=(
    "samsung_release/data/*"   
    "samsung_release/test_scripts/*"          
    "ui/data/*"
    "*/__pycache__/*"
    "*.pyc"
    "*.csv"
    "*.png"
    "*.gif"

)

KEEP_PKL=false
for arg in "$@"; do
    if [ "$arg" == "--pkl" ]; then
        KEEP_PKL=true
    fi
done

# 4. If --pkl was NOT found, add it to the exclusions
if [ "$KEEP_PKL" = false ]; then
    echo "Notice: Excluding .pkl files (use --pkl to include them)"
    EXCLUSIONS+=("*.pkl")
else
    echo "Notice: Including .pkl files in the archive."
fi

echo "Creating $OUTPUT_ZIP..."

# Run the zip command
zip -r "$OUTPUT_ZIP" "${RELEASE_DIR}" "${UI_DIR}" -x "${EXCLUSIONS[@]}"