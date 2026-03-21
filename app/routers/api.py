from pathlib import Path
from fastapi import APIRouter, File, HTTPException, UploadFile

from app.config import settings
from app.services.email_service import analyze_email_file
from app.utils.io_utils import ensure_dir

router = APIRouter(prefix='/api', tags=['multimodal-phishing'])


@router.get('/health')
def health_check():
    return {'status': 'ok', 'service': settings.app_name}


@router.post('/predict-email')
async def predict_email(file: UploadFile = File(...)):
    suffix = Path(file.filename or '').suffix.lower()
    if suffix != '.eml':
        raise HTTPException(status_code=400, detail='仅支持 .eml 邮件文件')

    upload_dir = settings.resolve_path(settings.upload_dir)
    ensure_dir(upload_dir)
    save_path = upload_dir / (file.filename or 'upload.eml')
    content = await file.read()
    save_path.write_bytes(content)

    try:
        return analyze_email_file(save_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'邮件检测失败: {e}')
