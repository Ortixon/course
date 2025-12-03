import uvicorn
import re
from fastapi import FastAPI, Request, Form, File, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("Увага: scikit-learn не знайдено. Метод TF-IDF буде недоступний.")

app = FastAPI()

templates = Jinja2Templates(directory="templates")
import os
if not os.path.exists("static"):
    os.makedirs("static")
app.mount("/static", StaticFiles(directory="static"), name="static")


def tokenize(text):
    """
    Розбиває текст на слова, ігноруючи розділові знаки та регістр.
    Повертає множину (set) унікальних слів.
    """
    words = re.findall(r'\w+', text.lower())
    return set(words)


def calculate_jaccard_similarity(text1, text2):
    """
    Обчислює подібність за методом Жаккара (Bag of Words / Множини слів).
    Формула: (Перетин множин) / (Об'єднання множин)
    """
    set1 = tokenize(text1)
    set2 = tokenize(text2)

    intersection = set1.intersection(set2)
    union = set1.union(set2)

    if not union:
        return 0.0

    return len(intersection) / len(union)


def calculate_tfidf_similarity(text1, text2):
    """
    Обчислює косинусну подібність на основі векторів TF-IDF.
    """
    if not HAS_SKLEARN:
        return 0.0
    
    try:
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform([text1, text2])
        similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return similarity
    except ValueError:
        return 0.0


async def extract_text_from_file(file_input: UploadFile) -> str:
    """
    Зчитує текст виключно з .txt файлів у кодуванні UTF-8.
    """
    if not file_input.filename:
        return ""

    content = ""
    if file_input.filename.lower().endswith('.txt'):
        file_bytes = await file_input.read()
        try:
            content = file_bytes.decode('utf-8')
        except UnicodeDecodeError:
            try:
                content = file_bytes.decode('cp1251')
            except Exception:
                content = ""
    
    return content


@app.get("/", response_class=HTMLResponse)
async def read_form(request: Request):
    return templates.TemplateResponse("index.html", {
        "request": request, 
        "result": None, 
        "text1": "", 
        "text2": "",
        "has_sklearn": HAS_SKLEARN
    })


@app.post("/", response_class=HTMLResponse)
async def process_form(
    request: Request, 
    text1: str = Form(""), 
    text2: str = Form(""),
    file1: UploadFile = File(None),
    file2: UploadFile = File(None),
    method: str = Form("bow")
):
    file_content1 = await extract_text_from_file(file1)
    file_content2 = await extract_text_from_file(file2)

    final_text1 = file_content1 if file_content1.strip() else text1
    final_text2 = file_content2 if file_content2.strip() else text2
    
    result_percent = 0.0
    
    if final_text1.strip() and final_text2.strip():
        similarity = 0.0
        
        if method == "tfidf" and HAS_SKLEARN:
            similarity = calculate_tfidf_similarity(final_text1, final_text2)
        else:
            similarity = calculate_jaccard_similarity(final_text1, final_text2)
            
        result_percent = round(similarity * 100, 2)

    return templates.TemplateResponse("index.html", {
        "request": request, 
        "result": result_percent, 
        "text1": final_text1, 
        "text2": final_text2,
        "selected_method": method,
        "has_sklearn": HAS_SKLEARN
    })


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)