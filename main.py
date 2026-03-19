# from pdf2image import convert_from_path
import fitz
from PIL import Image 
import pytesseract
import re
from sentence_transformers import SentenceTransformer

pytesseract.pytesseract.pytesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

path = "sample_scanned_file.pdf"
doc = fitz.open(path)

text_pages = []
for page_number in range(len(doc)):
    page = doc.load_page(page_number)
    pix = page.get_pixmap(dpi=300)  
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    
    text = pytesseract.image_to_string(img)
    text_pages.append(text)

full_text = "\n".join(text_pages)

# print(full_text)

def data_cleaning(text):
    
    text = re.sub(r"\b[A-Z]{3,}(?:\s+[A-Z]{3,})*\b", "", text)
    
    text = re.sub(r"\b\d{1,2}(st|nd|rd|th)?\s+\w+,\s+\d{4}\b", "", text)
    
    text = re.sub(r"\(?\d+\)?[\s-]?\d+", "", text)
    
    text = re.sub(r"(Dear\s+\w+,|Yours\s+sincerely,?)", "", text)
    
    text = re.sub(r"[^a-zA-Z0-9.,\s]", " ", text)
    
    text = re.sub(r"\s+", " ", text).strip()
    
    return text.lower()

cleaned_text = data_cleaning(full_text)
# print(cleaned_text)

model = SentenceTransformer('all-MiniLM-L6-v2') 

embeddings = model.encode(cleaned_text)

print(embeddings)








