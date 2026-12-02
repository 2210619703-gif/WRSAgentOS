"""用 COCO 检测权重定位。类别名是 yolo26n 自带的，不要同时开另一个 yolo 节点。"""

import asyncio
import hashlib
from pathlib import Path

from examples._session import use_local_token
from wrs_agent.nodes.serve import serve_node
from wrs_agent.nodes.vision import YoloNode

ROOT = Path(__file__).resolve().parents[2]
ENDPOINT = "tcp/127.0.0.1:7451"
ENV_ID = "voice-goal"
SESSION = "voice"
WEIGHTS = ROOT / ".local/models/yolo/yolo26n.pt"
SHA256 = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"
DEVICE = "0"
CONFIDENCE = .35


async def main():
    if not WEIGHTS.is_file():
        raise SystemExit(f"找不到本地权重：{WEIGHTS}")
    digest = hashlib.file_digest(WEIGHTS.open("rb"), "sha256").hexdigest()
    if digest != SHA256:
        raise SystemExit(f"yolo26n.pt 校验不符：{digest}")
    use_local_token(SESSION)
    print(f"检测权重：{WEIGHTS.name}（COCO，水杯类别名 cup）", flush=True)
    await serve_node(
        YoloNode, node_id="yolo", endpoint=ENDPOINT, env_id=ENV_ID,
        options={"weights": WEIGHTS, "weights_sha256": SHA256, "device": DEVICE,
                 "camera": "camera", "confidence": CONFIDENCE},
    )


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("目标定位节点已关闭。")
