# cartoon_character_identification

A simple Flask web app that identifies cartoon characters from uploaded JPG, PNG, or WEBP photos using Pillow, Pydantic, and Gemini (`gemini-3.5-flash-lite`).

## Features

- Upload a JPG, PNG, or WEBP photo (up to 12 MB) with an instant preview.
- Validates the real image format in memory with Pillow, fixes orientation, resizes to a max of 1024 px, and converts to a new JPEG.
- Does not store uploaded photos permanently.
- Uses `google-genai` (`gemini-3.5-flash-lite`) with a Pydantic schema to return structured details (`clues`, `is_cartoon`, `what_it_shows`, `name`, `series`, `confidence`, `description`, `appearance`, `personality`, `special_features`, `famous_for`).
- Clear error messages for invalid files, files over 12 MB, no internet connection, and free API limits (429).

## Setup & Run (Windows)

1. Create a `.env` file in the project folder with your Gemini API key:

   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

2. Create a virtual environment and install dependencies:

   ```cmd
   py -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```

3. Run the app:

   ```cmd
   .venv\Scripts\python app.py
   ```

4. Open `http://127.0.0.1:5000` in your browser.
