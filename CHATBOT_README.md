# Career Navigator AI — chatbot starter

This adds a first Streamlit chatbot interface to the existing Career Intelligence AI project.

## What the first version does
- Collects a self-assessed skill profile.
- Ranks occupations using existing O*NET skill levels/importance and BLS projection fields.
- Shows potential skill gaps.
- Uses the successful records in `data/processed/extraction_pilot_results.csv` to display and match extracted postings.
- Uses Gemini for conversational explanations grounded in the current profile and displayed project data.

## Important modeling note
The current `src/train_model.py` evaluates classification models but does not save a reusable trained model. This starter therefore uses the observed BLS employment-projection fields in career recommendations; it does **not yet use a saved classifier's predictions**. Adding model persistence and using predicted growth categories is the next technical step.

The `Skill Alignment` score is a heuristic, not a probability of being hired. The current extracted-posting dataset is only a small pilot, so job recommendations are limited until more postings are extracted.

## Setup (Mac)
1. Open Terminal and `cd` into this project folder.
2. Activate your existing virtual environment if you have one:
   `source .venv/bin/activate`
3. Install the chatbot dependencies:
   `pip install -r requirements-chatbot.txt
python -m pip install --upgrade "google-genai>=2.3.0"`
4. Create a local `.env` file in the project root with:
   `GEMINI_API_KEY=your_key_here`
5. Start the app:
   `streamlit run app.py`

Do not commit or share `.env`. It is intentionally not included in this starter archive.
