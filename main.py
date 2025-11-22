from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import uvicorn

app = FastAPI()
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def read_form(request: Request):
    return templates.TemplateResponse("index.html", {
        "request": request, "result": None, "text1": "", "text2": ""
    })

@app.post("/", response_class=HTMLResponse)
async def process_form(request: Request, text1: str = Form(...), text2: str = Form(...)):
    result = 0.0
    
    if text1.strip() and text2.strip():
        try:
            vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4))
            tfidf_matrix = vectorizer.fit_transform([text1, text2])
            similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            result = round(similarity * 100, 2)
        except ValueError:
            result = 0.0

    return templates.TemplateResponse("index.html", {
        "request": request, "result": result, "text1": text1, "text2": text2
    })

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)