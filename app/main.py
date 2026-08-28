import asyncio
import contextlib
import json
import os
import time
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types


MODEL = "gemini-3.1-flash-live-preview"

SLIDES_DIR = Path("data/slides")
SLIDE_COUNT = 11

SAMPLE_RATE = 16000
SLIDE_SEND_INTERVAL_S = 1.0


SYSTEM_INSTRUCTION = """
You are a real-time assistant for an international business meeting.

Before the meeting begins, you will receive all pitch-deck slide images
in exact ascending physical page order:

first image = Slide 1
second image = Slide 2
...
eleventh image = Slide 11

Retain and understand the actual content of all slides.

For every spoken question, analyze ONLY the current question and call
the function analyze_meeting_question exactly once.

Do NOT answer the participant's business question itself.

Rules:

- Analyze the semantic meaning of the spoken question.
- Compare it against the actual content of all provided slide images.
- Do NOT use simple keyword matching.
- primary_slide must be the single most useful slide.
- secondary_slides may contain zero to two additional useful slides.
- Do not duplicate primary_slide inside secondary_slides.
- Use only physical slide numbers 1 through 11.
- If no slide is materially useful, primary_slide may be null.
- intent must be concise snake_case.
- keywords must contain 2 to 5 useful words or phrases.
- Do not invent information that is not supported by the question
  or the pitch deck.
"""


ANALYZE_TOOL = {
    "function_declarations": [
        {
            "name": "analyze_meeting_question",
            "description": (
                "Analyze the current spoken meeting question "
                "using the preloaded pitch deck."
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "intent": {
                        "type": "STRING",
                        "description": (
                            "Concise snake_case label describing "
                            "the main intent."
                        ),
                    },
                    "keywords": {
                        "type": "ARRAY",
                        "items": {
                            "type": "STRING",
                        },
                        "description": (
                            "Two to five useful keywords or key phrases."
                        ),
                    },
                    "primary_slide": {
                        "type": "INTEGER",
                        "nullable": True,
                        "description": (
                            "Most useful slide number from 1 through 11, "
                            "or null."
                        ),
                    },
                    "secondary_slides": {
                        "type": "ARRAY",
                        "items": {
                            "type": "INTEGER",
                        },
                        "description": (
                            "Zero to two additional useful slide numbers."
                        ),
                    },
                },
                "required": [
                    "intent",
                    "keywords",
                    "primary_slide",
                    "secondary_slides",
                ],
            },
        }
    ]
}


app = FastAPI()

app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static",
)


@app.get("/")
async def index():
    return FileResponse("static/index.html")


def get_slide_paths() -> list[Path]:
    paths = [
        SLIDES_DIR / f"SLIDES_{i}.jpg"
        for i in range(1, SLIDE_COUNT + 1)
    ]

    missing = [
        str(path)
        for path in paths
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing slide images:\n"
            + "\n".join(missing)
        )

    return paths


def validate_result(args: dict) -> dict:
    intent = args.get("intent")
    keywords = args.get("keywords")
    primary_slide = args.get("primary_slide")
    secondary_slides = args.get(
        "secondary_slides",
        [],
    )

    if not isinstance(intent, str) or not intent:
        raise ValueError("invalid intent")

    if not isinstance(keywords, list):
        raise ValueError("keywords must be list")

    if not 2 <= len(keywords) <= 5:
        raise ValueError(
            f"keywords length invalid: {len(keywords)}"
        )

    if primary_slide is not None:
        if not isinstance(primary_slide, int):
            raise ValueError(
                "primary_slide must be int or null"
            )

        if not 1 <= primary_slide <= SLIDE_COUNT:
            raise ValueError(
                f"primary_slide out of range: "
                f"{primary_slide}"
            )

    if not isinstance(secondary_slides, list):
        raise ValueError(
            "secondary_slides must be list"
        )

    if len(secondary_slides) > 2:
        raise ValueError(
            "secondary_slides max length is 2"
        )

    clean_secondary = []

    for slide in secondary_slides:
        if not isinstance(slide, int):
            raise ValueError(
                "secondary slide must be int"
            )

        if not 1 <= slide <= SLIDE_COUNT:
            raise ValueError(
                f"secondary slide out of range: {slide}"
            )

        if slide != primary_slide:
            clean_secondary.append(slide)

    return {
        "intent": intent,
        "keywords": keywords,
        "primary_slide": primary_slide,
        "secondary_slides": clean_secondary,
    }


async def preload_slides(session, websocket: WebSocket):
    slide_paths = get_slide_paths()

    started = time.perf_counter()

    await websocket.send_json(
        {
            "type": "status",
            "message": (
                f"Preloading {len(slide_paths)} slides..."
            ),
        }
    )

    for slide_number, slide_path in enumerate(
        slide_paths,
        start=1,
    ):
        image_bytes = slide_path.read_bytes()

        await session.send_realtime_input(
            video=types.Blob(
                data=image_bytes,
                mime_type="image/jpeg",
            )
        )

        await websocket.send_json(
            {
                "type": "preload",
                "slide": slide_number,
                "total": len(slide_paths),
            }
        )

        if slide_number < len(slide_paths):
            await asyncio.sleep(
                SLIDE_SEND_INTERVAL_S
            )

    elapsed = time.perf_counter() - started

    await websocket.send_json(
        {
            "type": "ready",
            "slide_count": len(slide_paths),
            "preload_s": round(elapsed, 3),
        }
    )


async def gemini_receive_loop(
    session,
    websocket: WebSocket,
    state: dict,
):
    while True:
        async for response in session.receive():

            content = response.server_content

            if (
                content is not None
                and content.input_transcription
            ):
                text = (
                    content
                    .input_transcription
                    .text
                )

                if text:
                    await websocket.send_json(
                        {
                            "type": "transcript",
                            "text": text,
                        }
                    )

            if response.tool_call:
                for function_call in (
                    response.tool_call.function_calls
                ):
                    if (
                        function_call.name
                        != "analyze_meeting_question"
                    ):
                        continue

                    args = function_call.args or {}

                    result = validate_result(args)

                    latency_s = None

                    if state.get("audio_end_at") is not None:
                        latency_s = (
                            time.perf_counter()
                            - state["audio_end_at"]
                        )

                    print(
                        "[PERF][analysis] "
                        f"audio_end_at={state.get('audio_end_at')} "
                        f"latency_s={latency_s}"
                    )

                    await websocket.send_json(
                        {
                            "type": "analysis",
                            "result": result,
                            "latency_s": (
                                round(latency_s, 3)
                                if latency_s is not None
                                else None
                            ),
                        }
                    )

                    await session.send_tool_response(
                        function_responses=[
                            types.FunctionResponse(
                                id=function_call.id,
                                name=function_call.name,
                                response={
                                    "status": "received"
                                },
                            )
                        ]
                    )

            if (
                content is not None
                and content.turn_complete
            ):
                await websocket.send_json(
                    {
                        "type": "turn_complete",
                    }
                )


@app.websocket("/ws")
async def websocket_endpoint(
    websocket: WebSocket,
):
    await websocket.accept()

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        await websocket.send_json(
            {
                "type": "error",
                "message": (
                    "GEMINI_API_KEY is not set."
                ),
            }
        )
        await websocket.close()
        return

    state = {
        "audio_end_at": None,
    }

    client = genai.Client(
        api_key=api_key
    )

    config = {
        "response_modalities": ["AUDIO"],
        "input_audio_transcription": {},
        "tools": [ANALYZE_TOOL],
        "system_instruction": SYSTEM_INSTRUCTION,
    }

    receiver_task = None

    try:
        await websocket.send_json(
            {
                "type": "status",
                "message": "Connecting Gemini Live API...",
            }
        )

        async with client.aio.live.connect(
            model=MODEL,
            config=config,
        ) as session:

            await websocket.send_json(
                {
                    "type": "status",
                    "message": "Gemini Live connected.",
                }
            )

            #
            # Pitch deck is sent exactly once per browser session.
            #
            await preload_slides(
                session=session,
                websocket=websocket,
            )

            #
            # Keep receiving Gemini events continuously.
            #
            receiver_task = asyncio.create_task(
                gemini_receive_loop(
                    session=session,
                    websocket=websocket,
                    state=state,
                )
            )

            while True:
                message = await websocket.receive()

                if message["type"] == "websocket.disconnect":
                    break

                #
                # Binary = raw PCM16 / 16kHz / mono
                #
                audio_bytes = message.get("bytes")

                if audio_bytes is not None:
                    await session.send_realtime_input(
                        audio=types.Blob(
                            data=audio_bytes,
                            mime_type=(
                                "audio/pcm;rate=16000"
                            ),
                        )
                    )

                    continue

                text = message.get("text")

                if text is None:
                    continue

                try:
                    data = json.loads(text)
                except json.JSONDecodeError:
                    continue

                msg_type = data.get("type")

                if msg_type == "turn_start":
                    state["audio_end_at"] = None

                    await websocket.send_json(
                        {
                            "type": "status",
                            "message": "Listening...",
                        }
                    )

                elif msg_type == "audio_end":
                    #
                    # MVP:
                    # Browser explicitly marks end of question.
                    #
                    state["audio_end_at"] = (
                        time.perf_counter()
                    )

                    await session.send_realtime_input(
                        audio_stream_end=True
                    )

                    await websocket.send_json(
                        {
                            "type": "status",
                            "message": "Analyzing...",
                        }
                    )

    except WebSocketDisconnect:
        pass

    except Exception as exc:
        with contextlib.suppress(Exception):
            await websocket.send_json(
                {
                    "type": "error",
                    "message": (
                        f"{type(exc).__name__}: {exc}"
                    ),
                }
            )

    finally:
        if receiver_task is not None:
            receiver_task.cancel()

            with contextlib.suppress(
                asyncio.CancelledError
            ):
                await receiver_task