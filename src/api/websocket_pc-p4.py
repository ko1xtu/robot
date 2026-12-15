"""
uvicorn websocket_pc-p4:app --host 0.0.0.0 --port 8000
"""

import asyncio
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

# main.py and models.py live in ai/; make them importable when this file is
# loaded from api/ (or from the repository root).
_AI_DIR = Path(__file__).resolve().parent.parent / "ai"
if str(_AI_DIR) not in sys.path:
    sys.path.insert(0, str(_AI_DIR))

from main import FocusMonitor, MODE_IDS

monitor = FocusMonitor(
    mode="focus",
    # The monitor's default is 5 s, which makes the phone response feel laggy.
    # YOLO inference itself is only a few ms once warm, so poll twice a second.
    detect_interval=float(os.environ.get("DETECT_INTERVAL", "0.5")),
)

# One queue per connected client. The newest packet replaces the old one, so a
# slow client never builds a backlog. Only the writer task sends on a socket.
_clients = set()
_loop = None


def _on_change(state, info):
    """Push a changed control packet to every connected client."""
    loop = _loop
    if loop is None:
        return
    packet = state.to_bytes()

    def publish():
        for updates in list(_clients):
            while updates.full():
                updates.get_nowait()
            updates.put_nowait(packet)

    try:
        loop.call_soon_threadsafe(publish)
    except RuntimeError:
        pass                    # loop is shutting down


monitor.on_change = _on_change


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _loop
    _loop = asyncio.get_running_loop()
    print("loading models...", flush=True)
    # Loading the models is blocking, so keep it off the event loop.
    await asyncio.to_thread(monitor.start)
    print("models ready: ws://<host>:8000/ws", flush=True)
    try:
        yield
    finally:
        await asyncio.to_thread(monitor.stop)
        _loop = None


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    d = monitor.debug()
    return {
        "status": "ok",
        "mode": d["mode"],
        "mode_id": d["mode_id"],
        "movement": d["movement_in"],
        "action": d["action"],
        "detect_interval": monitor.detect_interval,
        "clients": len(_clients),
        "phone": d["phone"],
        "label": d["label"],
        "found": d["found"],
        "signals": d["signals"],
        "volume": d["volume"],
        "probabilities": d["probabilities"],
    }


@app.get("/")
def root():
    return {"websocket": "/ws", "health": "/health"}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    peer = websocket.client
    if peer is not None:
        print(f"Client connected from {peer.host}:{peer.port}", flush=True)
    else:
        print("Client connected", flush=True)

    updates = asyncio.Queue(maxsize=1)
    _clients.add(updates)
    updates.put_nowait(monitor.to_bytes())      # send the current state at once

    async def writer():
        try:
            while True:
                packet = await updates.get()
                await websocket.send_bytes(packet)
        except (WebSocketDisconnect, RuntimeError):
            pass

    writer_task = asyncio.create_task(writer())
    try:
        while True:
            # Wait for a 3-byte state packet from the robot.
            data_rec = await websocket.receive_bytes()
            print(f"Received: {data_rec.hex(' ')}")

            try:
                monitor.receive_bytes(data_rec)
            except ValueError as exc:
                # Bad/short packet: report it and keep the connection alive.
                print(f"Ignoring packet: {exc}", file=sys.stderr, flush=True)
                continue

            # Acknowledge every valid packet, even when the control packet is
            # unchanged (on_change only fires when the bytes actually change).
            packet = monitor.to_bytes()
            while updates.full():
                updates.get_nowait()
            updates.put_nowait(packet)
    except WebSocketDisconnect:
        print("Client disconnected")
    finally:
        _clients.discard(updates)
        writer_task.cancel()
        try:
            await writer_task
        except asyncio.CancelledError:
            pass


async def _demo_client(url, interval, mode, movement, volume, movement_interval=30.0):
    """Fake robot: send 3-byte packets and print everything the server emits."""
    from websockets.asyncio.client import connect

    mode_id = MODE_IDS[mode] if isinstance(mode, str) else int(mode)
    loop = asyncio.get_running_loop()
    started = loop.time()

    async def reader(ws):
        async for message in ws:
            if isinstance(message, str):
                print(f"<- text {message}", flush=True)
            elif len(message) == 4:
                vol, movement_out, action, out_mode = message
                print(f"<- {message.hex(' ')}  volume={vol} "
                      f"movement={movement_out} action={action} mode={out_mode}",
                      flush=True)
            else:
                print(f"<- {message.hex(' ')} ({len(message)} bytes)", flush=True)

    try:
        async with connect(url) as ws:
            print(f"connected to {url} (Ctrl+C to stop)", flush=True)
            reader_task = asyncio.create_task(reader(ws))
            try:
                while True:
                    if movement_interval > 0:
                        elapsed = loop.time() - started
                        on = int(elapsed // movement_interval) % 2 == 0
                        movement_now = movement if on else 1 - movement
                    else:
                        movement_now = movement
                    packet = bytes((volume, movement_now, mode_id))
                    print(f"-> {packet.hex(' ')}  volume={volume} "
                          f"movement={movement_now} mode={mode}", flush=True)
                    await ws.send(packet)
                    await asyncio.sleep(interval)
            finally:
                reader_task.cancel()
                await asyncio.gather(reader_task, return_exceptions=True)
    except OSError as exc:
        print(f"cannot connect to {url}: {exc}")
        print("start the server first: "
              "uvicorn websocket_pc-p4:app --host 0.0.0.0 --port 8000")


if __name__ == "__main__":
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--demo", action="store_true",
        help="run a fake robot client instead of the server",
    )
    parser.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    parser.add_argument("--interval", type=float, default=1.0,
                        help="seconds between fake packets")
    parser.add_argument("--mode", choices=("chill", "neutral", "focus"),
                        default="focus", help="fake mode (default: focus)")
    parser.add_argument("--movement", type=int, choices=(0, 1), default=1,
                        help="fake movement echo (default: 1)")
    parser.add_argument("--movement-interval", type=float, default=30.0,
                        help="seconds between movement 0/1 switches (default: 30)")
    parser.add_argument("--volume", type=int, default=255,
                        help="fake volume 0..255 (default: 255)")
    args = parser.parse_args()

    if args.demo:
        try:
            asyncio.run(_demo_client(args.url, args.interval,
                                     args.mode, args.movement,
                                     max(0, min(255, args.volume)),
                                     args.movement_interval))
        except KeyboardInterrupt:
            print("\ndemo stopped")
    else:
        uvicorn.run(app, host="0.0.0.0", port=8000)
