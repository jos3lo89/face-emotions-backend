# app/main.py
from fastapi import FastAPI, UploadFile, File, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from .model import EmotionModel

app = FastAPI(title="Facial Emotion Detection - PyTorch API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # en producción limita esto
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = EmotionModel()


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen")

    image_bytes = await file.read()

    try:
        result = model.predict(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return result


@app.websocket("/ws/emotion")
async def websocket_emotion(websocket: WebSocket):
    """
    WebSocket para análisis de emociones en tiempo real.
    Recibe frames de video (bytes de imagen) y devuelve
    { emotion, probabilities } en JSON.
    """
    await websocket.accept()
    print("Cliente WebSocket conectado para emociones en tiempo real.")

    try:
        while True:
            # Recibir imagen en bytes (blob desde el frontend)
            image_bytes = await websocket.receive_bytes()

            try:
                result = model.predict(image_bytes)
                # result ya es: {"emotion": "...", "probabilities": {...}}
                await websocket.send_json(result)
            except ValueError as e:
                await websocket.send_json({"error": str(e)})
            except Exception as e:
                await websocket.send_json({"error": f"Error interno: {e}"})

    except WebSocketDisconnect:
        print("Cliente WebSocket desconectado.")
    except Exception as e:
        print(f"Error en la conexión WebSocket: {e}")
        await websocket.close(code=1011)
