from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.routers.api import router as api_router
from app.routers.web import router as web_router

app = FastAPI(title=settings.app_name, debug=settings.debug)
app.mount('/static', StaticFiles(directory=str(settings.base_dir / 'app' / 'static')), name='static')
app.include_router(web_router)
app.include_router(api_router)


@app.get('/ping')
def ping():
    return {'message': 'pong'}
