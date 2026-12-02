"""WebSocket CLI; import robot policies from xense0vla.inference for local use."""

import argparse
import logging
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")

try:
    from .websocket_policy_server import WebsocketPolicyServer
except ImportError:
    from deploy.websocket_policy_server import WebsocketPolicyServer


def build_server_metadata(model, robot_name: str | None = None) -> dict:
    selected_robot = robot_name or getattr(getattr(model, "data_config", None), "data_name", None)
    if not selected_robot or selected_robot == "multi":
        raise ValueError("robot_name is required when the checkpoint does not select one robot.")
    return {**model.get_metadata(), "robot_name": selected_robot}


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Launch the Qwen3.5 VLA WebSocket policy server")

    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help=(
            "Exported hf_ckpt or standalone action_policy directory with weights and deployment assets."
        ),
    )

    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="WebSocket bind address (defaults to 127.0.0.1; pass 0.0.0.0 explicitly to expose on LAN)",
    )

    parser.add_argument(
        "--api_key",
        "--api-key",
        default=os.environ.get("POLICY_API_KEY"),
        help="Optional API key required in the Authorization: Api-Key <key> header",
    )

    parser.add_argument(
        "--max_size_mb",
        "--max-size-mb",
        type=int,
        default=64,
        help="Maximum WebSocket message size in MiB (default: 64)",
    )

    parser.add_argument(
        "--use_length",
        type=int,
        default=-1,
        help=(
            "Number of actions returned/consumed from each model chunk; "
            "-1 uses the checkpoint's complete chunk_size"
        ),
    )

    parser.add_argument(
        "--chunk_ret",
        type=str2bool,
        default=True,
        help="Return the action chunk (true) or one action per request (false)",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8006,
        help="WebSocket server port",
    )

    parser.add_argument(
        "--robot_name",
        default=None,
        help="Robot config name; defaults to data.data_name in the checkpoint manifest",
    )

    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float32"),
        default="bfloat16",
        help="Inference dtype; bfloat16 is recommended on supported GPUs",
    )

    parser.add_argument(
        "--use_compile",
        "--use-compile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Compile the Qwen3.5 action inference path after eager loading.",
    )

    parser.add_argument("--policy", choices=("auto", "action_policy", "vla"), default="auto")
    args = parser.parse_args()

    from xense0vla.inference import ActionPolicy, VLAPolicy
    from xense0vla.inference.policy import RobotPolicy, set_seed_everywhere

    set_seed_everywhere(42)
    policy_class = {"auto": RobotPolicy, "action_policy": ActionPolicy, "vla": VLAPolicy}[args.policy]
    model = policy_class(
        args.model_path,
        use_length=args.use_length,
        chunk_ret=args.chunk_ret,
        use_bf16=args.dtype == "bfloat16",
        use_fp32=args.dtype == "float32",
        use_compile=args.use_compile,
        robot_name=args.robot_name,
    )
    model_server = WebsocketPolicyServer(
        model,
        host=args.host,
        port=args.port,
        metadata=build_server_metadata(model, args.robot_name),
        api_key=args.api_key,
        max_size=args.max_size_mb * 1024 * 1024 if args.max_size_mb > 0 else None,
    )
    model_server.serve_forever()


if __name__ == "__main__":
    main()
