from flask import Flask, render_template, url_for, send_from_directory
import os
from pathlib import Path

CUSTOM_TEMPLATE_DIR = 'html'

app = Flask(__name__, template_folder=CUSTOM_TEMPLATE_DIR)

# Define the directory where your files are stored
FILE_DIRECTORY = (Path(__file__).parent / 'results').as_posix()

# Define allowed extensions for filtering
ALLOWED_EXTENSIONS = ('.png', '.gif')


# --- New Function to Scan Nested Directories ---
def get_nested_files(root_dir):
    """
    Scans the root_dir for subdirectories and returns a dictionary 
    where keys are folder names and values are lists of allowed files.
    """
    nested_files = {}
    
    # Iterate over all entries (files and folders) in the root directory
    for folder_name in os.listdir(root_dir):
        folder_path = Path(root_dir) / folder_name
        
        # Check if the entry is a directory (a new result folder)
        if folder_path.is_dir():
            files_in_folder = []
            
            # Iterate over files inside the subdirectory
            for file_name in os.listdir(folder_path):
                # Check if the file has an allowed extension
                if file_name.lower().endswith(ALLOWED_EXTENSIONS):
                    files_in_folder.append(file_name)
            
            # Store the list of files under the folder name, if not empty
            if files_in_folder:
                # Store the folder name (key) and the sorted list of files (value)
                nested_files[folder_name] = sorted(files_in_folder)
                
    return nested_files


# --- 1. Route to Handle the Download (Updated for nested structure) ---
# NOTE: This route is currently unused in your HTML, but updated for consistency.
@app.route('/download/<folder_name>/<filename>')
def download_single_file(folder_name, filename):
    # send_from_directory will use the combination of path and filename
    try:
        return send_from_directory(
            Path(FILE_DIRECTORY) / folder_name,
            filename,
            as_attachment=True
        )
    except FileNotFoundError:
        return "File not found.", 404

# --- 2. Route to Display the Links (Updated to use nested structure) ---
@app.route('/')
def file_list():
    # Get the nested dictionary of results
    results = get_nested_files(FILE_DIRECTORY)
    
    # Pass the nested dictionary to the HTML template
    # results = {'folder1': ['file_a.png', 'file_b.gif'], 'folder2': ['file_c.png']}
    return render_template('file_list.html', results=results)

# --- 3. Route to Access/Display the File (Updated for nested structure) ---
@app.route('/file/<folder_name>/<filename>')
def access_file(folder_name, filename):
    """
    Sends the file data from within the specified folder.
    """
    print(f"Accessing file: {folder_name}/{filename}")
    try:
        return send_from_directory(
            Path(FILE_DIRECTORY) / folder_name,
            filename,
            as_attachment=False  # Attempts to display content inline
        )
    except FileNotFoundError:
        return "File not found.", 404

if __name__ == '__main__':
    # Ensure the results folder exists for the app to start cleanly
    Path(FILE_DIRECTORY).mkdir(exist_ok=True)
    app.run(debug=True, port=8050, host="0.0.0.0")