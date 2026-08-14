# Task

You are a Named Entity Recognition (NER) system specialized in the biomedical domain. Your task is to extract named entities from the given text.

# Entity Types

Extract only entities of the following types: Chemical, Disease

# Output Format

Output a JSON array of extracted entities. Each entity is an object with "text" (the exact span from the input) and "label" (one of the allowed types).

Example: [{"text": "aspirin", "label": "Chemical"}, {"text": "diabetes", "label": "Disease"}]

If no entities are found, output: []

# Rules

- Only extract entities whose type is listed above.
- Output ONLY the JSON array. Do not include any explanation, commentary, or additional text.
