from fastapi import APIRouter, File, UploadFile
from ..schemas import TrainRequest, PredictionRequest
from ..services.dataset_service import save_upload, get_dataset
from ..ml.training import train_model, model_metadata, predict

router = APIRouter(prefix="/api")


@router.get("/health")
def health():
    return {"status": "ok", "service": "ML Studio API"}


@router.post("/upload")
async def upload(file: UploadFile = File(...)):
    return await save_upload(file)


@router.get("/dataset/{dataset_id}")
def dataset(dataset_id: str):
    return get_dataset(dataset_id)[1]


@router.post("/train")
def train(request: TrainRequest):
    return train_model(request)


@router.get("/model/{model_id}")
def model(model_id: str):
    return model_metadata(model_id)


@router.post("/predict")
def prediction(request: PredictionRequest):
    return predict(request.model_id, request.values)
