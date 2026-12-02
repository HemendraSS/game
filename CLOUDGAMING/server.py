import asyncio
import ctypes
import json
import logging
import os
import socket
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path

import av
import cv2
import dxcam
from dxcam.core.dxgi_duplicator import DXGIDuplicator
import numpy as np
import vgamepad as vg
from aiohttp import web
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("cloudgaming")

# Prevent Windows from turning off the display or going to sleep during streaming
try:
    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001
    ES_DISPLAY_REQUIRED = 0x00000002
    ctypes.windll.kernel32.SetThreadExecutionState(
        ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
    )
    logger.info("System keep-awake enabled (prevents display sleep during cloud gaming).")
except Exception as e:
    logger.debug(f"SetThreadExecutionState notice: {e}")

# Monkey-patch DXGIDuplicator._duplicate_output to ensure all recovery threads connect to 'default' desktop
_orig_duplicate_output = DXGIDuplicator._duplicate_output

def _safe_duplicate_output(self, output, device):
    try:
        u32 = ctypes.windll.user32
        hdesk = u32.OpenDesktopW("default", 0, False, 0x01FF)
        if hdesk:
            u32.SetThreadDesktop(hdesk)
    except Exception:
        pass
    return _orig_duplicate_output(self, output, device)

DXGIDuplicator._duplicate_output = _safe_duplicate_output

# Support target_fps argument in dxcam.create transparently
_orig_dxcam_create = dxcam.create

def _dxcam_create_wrapper(*args, **kwargs):
    target_fps = kwargs.pop("target_fps", None)
    cam = _orig_dxcam_create(*args, **kwargs)
    if target_fps is not None:
        cam.target_fps = target_fps
    return cam

dxcam.create = _dxcam_create_wrapper

# Track active WebRTC peer connections
pcs = set()

# Initialize Virtual Xbox 360 Gamepad
logger.info("Initializing virtual Xbox 360 gamepad...")
gamepad = vg.VX360Gamepad()
logger.info("Virtual gamepad ready (ViGEmBus driver connected).")

# Global singleton camera instance for instantaneous re-connections and 0 duplicator churn
_global_camera = None

def get_or_create_camera(target_fps=60):
    global _global_camera
    if _global_camera is not None:
        return _global_camera

    result = {}
    def _worker():
        try:
            u32 = ctypes.windll.user32
            hdesk = u32.OpenDesktopW("default", 0, False, 0x01FF)
            if hdesk:
                u32.SetThreadDesktop(hdesk)
        except Exception:
            pass

        # Initialize dxcam targeting 60 FPS and BGR color
        cam = dxcam.create(output_color="BGR", target_fps=target_fps)
        try:
            cam.start(target_fps=target_fps, video_mode=True)
            logger.info(f"DXCam background {target_fps} FPS capture thread started.")
        except Exception as err:
            logger.warning(f"Continuous capture start fallback: {err}")
        result["cam"] = cam

    t = threading.Thread(target=_worker)
    t.start()
    t.join()
    _global_camera = result.get("cam")
    return _global_camera


class ScreenCaptureTrack(VideoStreamTrack):
    """
    Custom WebRTC VideoStreamTrack capturing the screen at 60 FPS using DXCam,
    resized to 1280x720 for ultra-low latency and optimized encoding.
    """
    kind = "video"

    def __init__(self, fps=60):
        super().__init__()
        self.fps = fps
        self.time_base = Fraction(1, 90000)
        self.pts = 0
        self.frame_interval = 1.0 / self.fps
        self.next_time = time.perf_counter()
        self.last_frame = None
        self.camera = get_or_create_camera(target_fps=self.fps)

    async def recv(self):
        # Precise frame pacing at target FPS
        now = time.perf_counter()
        wait_time = self.next_time - now
        if wait_time > 0:
            await asyncio.sleep(wait_time)
        self.next_time = max(time.perf_counter(), self.next_time + self.frame_interval)

        frame = None
        if self.camera:
            if hasattr(self.camera, "is_capturing") and self.camera.is_capturing:
                frame = self.camera.get_latest_frame()
            if frame is None:
                frame = self.camera.grab()

        if frame is None:
            if self.last_frame is not None:
                frame = self.last_frame
            else:
                frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        else:
            self.last_frame = frame

        # Resize frame to 1280x720 using linear interpolation BEFORE converting to VideoFrame
        frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_LINEAR)

        # Convert numpy array to av.VideoFrame with format bgr24 and set pts
        video_frame = av.VideoFrame.from_ndarray(frame, format="bgr24")
        video_frame.pts = self.pts
        video_frame.time_base = self.time_base
        self.pts += int(90000 / self.fps)
        return video_frame


def handle_controller_input(data: dict):
    """
    Maps incoming WebRTC JSON controller state to virtual Xbox 360 inputs.
    """
    button_mapping = {
        "btn_a": vg.XUSB_BUTTON.XUSB_GAMEPAD_A,
        "btn_b": vg.XUSB_BUTTON.XUSB_GAMEPAD_B,
        "btn_x": vg.XUSB_BUTTON.XUSB_GAMEPAD_X,
        "btn_y": vg.XUSB_BUTTON.XUSB_GAMEPAD_Y,
        "btn_lb": vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_SHOULDER,
        "btn_rb": vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_SHOULDER,
        "btn_back": vg.XUSB_BUTTON.XUSB_GAMEPAD_BACK,
        "btn_start": vg.XUSB_BUTTON.XUSB_GAMEPAD_START,
        "btn_ls": vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_THUMB,
        "btn_rs": vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_THUMB,
        "dpad_up": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_UP,
        "dpad_down": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_DOWN,
        "dpad_left": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_LEFT,
        "dpad_right": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_RIGHT,
        "btn_guide": vg.XUSB_BUTTON.XUSB_GAMEPAD_GUIDE,
    }

    # Digital buttons
    for key, button_flag in button_mapping.items():
        if key in data:
            if data[key]:
                gamepad.press_button(button=button_flag)
            else:
                gamepad.release_button(button=button_flag)

    # Joysticks (-1.0 to 1.0)
    # Invert Y axis: HTML5 Gamepad API has -1 for Up, +1 for Down.
    # XInput/Xbox 360 standard has +1 for Up, -1 for Down.
    if "ls_x" in data and "ls_y" in data:
        gamepad.left_joystick_float(
            x_value_float=float(data["ls_x"]),
            y_value_float=-float(data["ls_y"])
        )

    if "rs_x" in data and "rs_y" in data:
        gamepad.right_joystick_float(
            x_value_float=float(data["rs_x"]),
            y_value_float=-float(data["rs_y"])
        )

    # Analog Triggers (0.0 to 1.0)
    if "trig_l" in data:
        gamepad.left_trigger_float(value_float=float(data["trig_l"]))

    if "trig_r" in data:
        gamepad.right_trigger_float(value_float=float(data["trig_r"]))

    gamepad.update()


async def index(request):
    html_path = Path(__file__).parent / "index.html"
    return web.FileResponse(html_path)


async def offer(request):
    params = await request.json()
    offer_desc = RTCSessionDescription(sdp=params["sdp"], type=params["type"])

    pc = RTCPeerConnection()
    pcs.add(pc)
    logger.info("New WebRTC peer connection initiated.")

    # Create and add the DXCam video track (60 FPS, resized to 720p)
    video_track = ScreenCaptureTrack(fps=60)
    pc.addTrack(video_track)

    @pc.on("datachannel")
    def on_datachannel(channel):
        logger.info(f"Incoming WebRTC DataChannel established: '{channel.label}'")

        @channel.on("message")
        def on_message(message):
            try:
                data = json.loads(message)
                handle_controller_input(data)
            except Exception as e:
                logger.error(f"Error handling gamepad packet: {e}")

        @channel.on("close")
        def on_close():
            logger.info("DataChannel closed; releasing gamepad inputs.")
            gamepad.reset()
            gamepad.update()

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        logger.info(f"PeerConnection state: {pc.connectionState}")
        if pc.connectionState in ("failed", "closed"):
            await pc.close()
            pcs.discard(pc)
            gamepad.reset()
            gamepad.update()

    await pc.setRemoteDescription(offer_desc)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return web.json_response({
        "sdp": pc.localDescription.sdp,
        "type": pc.localDescription.type
    })


async def on_shutdown(app):
    global _global_camera
    coros = [pc.close() for pc in pcs]
    await asyncio.gather(*coros)
    pcs.clear()
    gamepad.reset()
    gamepad.update()
    if _global_camera:
        try:
            _global_camera.stop()
        except Exception:
            pass
    logger.info("Server shutdown complete.")


def get_all_ips():
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ips.add(s.getsockname()[0])
        s.close()
    except Exception:
        pass

    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127.") and not ip.startswith("169.254."):
                ips.add(ip)
    except Exception:
        pass

    return sorted(list(ips))


def main():
    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_post("/offer", offer)
    app.on_shutdown.append(on_shutdown)

    # Pre-initialize screen capture
    get_or_create_camera(target_fps=60)

    port = 8080
    all_ips = get_all_ips()

    print("=" * 65, flush=True)
    print(" 🚀 WEBRTC ULTRA-LOW LATENCY CLOUD GAMING HOST SERVER", flush=True)
    print("=" * 65, flush=True)
    print(f" Host Machine     : HP Omen 16 (NVIDIA RTX 5050)", flush=True)
    print(f" Target Framerate : 60 FPS (Hardware DXCam Capture -> 720p 60fps)", flush=True)
    print(f" Virtual Gamepad  : Xbox 360 Controller (ViGEmBus)", flush=True)
    print("-" * 65, flush=True)
    print(" Available Network URLs for your Client / Mac:", flush=True)
    for ip in all_ips:
        print(f"   👉 http://{ip}:{port}", flush=True)
    print(f" Local URL (Host) : http://localhost:{port}", flush=True)
    print("=" * 65, flush=True)
    print("Type the URL above into your Mac's browser and click 'Connect'.\n", flush=True)
    sys.stdout.flush()

    web.run_app(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
