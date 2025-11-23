from fastapi import FastAPI, Request, Form, File, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import uvicorn
import io
from PIL import Image
import pytesseract
from pypdf import PdfReader
from fastapi.staticfiles import StaticFiles 

app = FastAPI()
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static") 

async def extract_text(text_input: str, file_input: UploadFile) -> str:
    content = ""

    if file_input.filename:
        file_bytes = await file_input.read()
        filename = file_input.filename.lower()

        if filename.endswith('.pdf'):
            try:
                pdf_file = io.BytesIO(file_bytes)
                reader = PdfReader(pdf_file)
                
                text_pages = []
                for page in reader.pages:
                    text_pages.append(page.extract_text() or "")
                
                content = "\n".join(text_pages)
            except Exception as e:
                print(f"Ошибка чтения PDF: {e}")

        elif file_input.content_type.startswith('image/') or filename.endswith(('.png', '.jpg', '.jpeg')):
            try:
                image = Image.open(io.BytesIO(file_bytes))
                content = pytesseract.image_to_string(image, lang='rus+eng')
            except Exception as e:
                print(f"Ошибка OCR: {e}")

        else:
            try:
                content = file_bytes.decode('utf-8')
            except UnicodeDecodeError:
                try:
                    content = file_bytes.decode('cp1251')
                except:
                    content = ""
    

    if not content.strip():
        content = text_input
        
    return content

@app.get("/", response_class=HTMLResponse)
async def read_form(request: Request):
    return templates.TemplateResponse("index.html", {
        "request": request, "result": None, "text1": "", "text2": ""
    })

@app.post("/", response_class=HTMLResponse)
async def process_form(
    request: Request, 
    text1: str = Form(""), 
    text2: str = Form(""),
    file1: UploadFile = File(None),
    file2: UploadFile = File(None)
):
    processed_text1 = await extract_text(text1, file1)
    processed_text2 = await extract_text(text2, file2)
    
    result = 0.0
    
    if processed_text1.strip() and processed_text2.strip():
        try:
            vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4))
            tfidf_matrix = vectorizer.fit_transform([processed_text1, processed_text2])
            similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            result = round(similarity * 100, 2)
        except ValueError:
            result = 0.0

    return templates.TemplateResponse("index.html", {
        "request": request, 
        "result": result, 
        "text1": processed_text1, 
        "text2": processed_text2
    })

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)