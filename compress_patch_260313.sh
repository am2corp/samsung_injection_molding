#!/bin/bash

OUTPUT_ZIP="patch_code_260313.zip"

FILES=(
"./samsung_release/injection_simulation/__init__.py"
"./samsung_release/injection_simulation/src/pkg_module_tuple/DataSet/PhoneFillTime/DataSetPhoneFilltimeFull.py"
"./samsung_release/injection_simulation/src/pkg_module_tuple/Features/PhoneFillTime/FeatRunnerDirection.py"
"./samsung_release/injection_simulation/src/pkg_module_tuple/RawData/PhoneFillTime/RawDataForPhoneFillTime_df.py"
)

echo "Creating $OUTPUT_ZIP..."

# Run the zip command
zip -r "$OUTPUT_ZIP" "${FILES[@]}"