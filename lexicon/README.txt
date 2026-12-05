Put medicine lists here (.csv or .xlsx). They are merged automatically.

Each file needs one column with the brand / medicine name (a header containing
"brand", "medicine", "drug", "product" or "name") and optionally one with the
generic name (header containing "generic", "composition" or "salt").
Other columns are ignored.

Restart the app (or press R in Streamlit) after adding a file.
Check the result with:   python -m nlp.medicine_db

user_added.csv is created by the app when users add new names - keep it.

Do NOT use datasets whose medicine names are synthetic / randomly generated:
they add names that do not exist and cause false matches.
Check each dataset's licence before using or redistributing it.
