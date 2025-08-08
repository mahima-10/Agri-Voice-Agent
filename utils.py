import re

def strip_markdown(text):
    """Removes common markdown formatting for cleaner TTS output."""
    if not text:
        return ""
    
    # Remove headings (e.g., # Heading)
    text = re.sub(r'^#+\s*', '', text, flags=re.MULTILINE)
    
    # Remove bold, italics, etc. (**text**, *text*)
    text = re.sub(r'(\*\*|__|\*|_)', '', text)
    
    # Remove bullet points (-, *, +) at the beginning of a line
    text = re.sub(r'^\s*[\*-]\s+', '', text, flags=re.MULTILINE)
    
    # Remove extra spaces and newlines
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text