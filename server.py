from fastapi import FastAPI, WebSocket, UploadFile, WebSocketDisconnect
from fastapi.responses import FileResponse
import asyncio
import os
from pathlib import Path
from AgenticAiAgent.agent import deepgram_node, rag_node, elevenlabs_node, AgentState

app = FastAPI()

@app.websocket("/ws/agent")
async def websocket_agent(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            # Receive audio file
            data = await websocket.receive_bytes()
            
            # Save temporary file
            tmp_file_path = "tmp_input.wav"
            with open(tmp_file_path, "wb") as f:
                f.write(data)

            # --- STT Node ---
            state = AgentState()
            # Here you should replace deepgram_node with actual audio -> text conversion
            # For now we fake it:
            state["user_query"] = "simulate STT output from audio"
            state = deepgram_node(state)

            # --- RAG Node ---
            state = rag_node(state)

            # --- TTS Node ---
            state = elevenlabs_node(state)

            # Send TTS audio back
            tts_path = state.get("tts_output")
            if tts_path and Path(tts_path).exists():
                with open(tts_path, "rb") as f:
                    audio_bytes = f.read()
                await websocket.send_bytes(audio_bytes)
            
            # Optionally remove temp files
            os.remove(tmp_file_path)
            if tts_path:
                os.remove(tts_path)

    except WebSocketDisconnect:
        print("Client disconnected")
